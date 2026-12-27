// 8-bit matrix multiplies for the prefill, and the kernels that take numbers into 8 bits and back.
//
// Tensor Cores multiply 8-bit integers at twice the rate of bf16. With one scale t per input row and one scale r per output,
//     y[n, o] = t[n] r[o] sum_i q[n, i] W8[o, i],     and the sum is exact in 32 bits.
// A few input channels are much larger than the others and would leave them only a few of the 255 steps. So channel i is
// divided by a fixed s[i], and column i of the weights multiplied by it. That is free: s is folded into the RMSNorm weights
// and into the scales of the "up" half of SwiGLU.
// Whatever reads a product applies t and r while loading it: conv1d_prefill.cu, gdn_prefill.cu, gated_rmsnorm.cu, and here.
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <stdint.h>
using bf16 = __nv_bfloat16;

union Bytes { uint4 u; int8_t e[16]; __device__ Bytes() {} };
union Halves { uint4 u[2]; bf16 e[16]; __device__ Halves() {} };
__device__ __forceinline__ Halves load(const bf16* p) {
    Halves v;
    v.u[0] = reinterpret_cast<const uint4*>(p)[0];
    v.u[1] = reinterpret_cast<const uint4*>(p)[1];
    return v;
}
__device__ __forceinline__ float warp_max(float m) {
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    return m;
}
__device__ __forceinline__ void store8(int8_t* p, const float (&f)[16], float k) {
    Bytes b;
    #pragma unroll
    for (int i = 0; i < 16; ++i) b.e[i] = (int8_t)__float2int_rn(f[i] * k);
    *reinterpret_cast<uint4*>(p) = b.u;
}

// rows of 1024:  x = h / rms(h) * w,   t = max|x| / 127,   q = x / t
__global__ void __launch_bounds__(64) norm8_k(const bf16* __restrict__ h, const float* __restrict__ w, int8_t* __restrict__ q,
                                              float* __restrict__ t, float eps) {
    __shared__ float sum[2], top[2];
    const int id = threadIdx.x;
    const size_t p = (size_t)blockIdx.x * 1024 + id * 16;
    const Halves v = load(h + p);
    float f[16], ss = 0.f, m = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 g = reinterpret_cast<const float4*>(w + id * 16)[i];
        const float gi[4] = {g.x, g.y, g.z, g.w};
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float x = float(v.e[4 * i + e]);
            ss = fmaf(x, x, ss);
            f[4 * i + e] = x * gi[e];
            m = fmaxf(m, fabsf(f[4 * i + e]));
        }
    }
    for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    m = warp_max(m);
    if (id % 32 == 0) { sum[id / 32] = ss; top[id / 32] = m; }
    __syncthreads();
    m = fmaxf(fmaxf(top[0], top[1]), 1e-20f);
    store8(q + p, f, 127.f / m);
    if (id == 0) t[blockIdx.x] = m * rsqrtf((sum[0] + sum[1]) * (1.f / 1024) + eps) * (1.f / 127);
}

// rows of [gate | up], 3584 numbers each, from an 8-bit multiply:  d = silu(gate) * up,   td = max|d| / 127,   q = d / td
constexpr int WIDTH = 3584, THREADS = WIDTH / 16;
__global__ void __launch_bounds__(THREADS) swiglu8_k(const int* __restrict__ Y, const float* __restrict__ t, const float* __restrict__ rg,
                                                     const float* __restrict__ ru, int8_t* __restrict__ q, float* __restrict__ td) {
    __shared__ float top[THREADS / 32];
    const int id = threadIdx.x, i0 = id * 16;
    const size_t n = blockIdx.x;
    const int* y = Y + n * 2 * WIDTH + i0;
    const float s = t[n];
    float d[16], m = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int4 g = reinterpret_cast<const int4*>(y)[i], u = reinterpret_cast<const int4*>(y + WIDTH)[i];
        const float4 a = reinterpret_cast<const float4*>(rg + i0)[i], b = reinterpret_cast<const float4*>(ru + i0)[i];
        const float gs[4] = {g.x * a.x, g.y * a.y, g.z * a.z, g.w * a.w}, us[4] = {u.x * b.x, u.y * b.y, u.z * b.z, u.w * b.w};
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float x = gs[e] * s;
            d[4 * i + e] = x / (1.f + __expf(-x)) * (us[e] * s);
            m = fmaxf(m, fabsf(d[4 * i + e]));
        }
    }
    m = warp_max(m);
    if (id % 32 == 0) top[id / 32] = m;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < THREADS / 32; ++i) m = fmaxf(m, top[i]);
    m = fmaxf(m, 1e-20f);
    store8(q + n * WIDTH + i0, d, 127.f / m);
    if (id == 0) td[n] = m * (1.f / 127);
}

// h += t r Y, rows of 1024
__global__ void __launch_bounds__(64) add8_k(bf16* __restrict__ h, const int* __restrict__ Y, const float* __restrict__ t,
                                             const float* __restrict__ r) {
    const size_t p = (size_t)blockIdx.x * 1024 + threadIdx.x * 16;
    const float s = t[blockIdx.x];
    Halves v = load(h + p);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int4 y = reinterpret_cast<const int4*>(Y + p)[i];
        const float4 k = reinterpret_cast<const float4*>(r + threadIdx.x * 16)[i];
        v.e[4 * i] = bf16(float(v.e[4 * i]) + y.x * s * k.x);
        v.e[4 * i + 1] = bf16(float(v.e[4 * i + 1]) + y.y * s * k.y);
        v.e[4 * i + 2] = bf16(float(v.e[4 * i + 2]) + y.z * s * k.z);
        v.e[4 * i + 3] = bf16(float(v.e[4 * i + 3]) + y.w * s * k.w);
    }
    reinterpret_cast<uint4*>(h + p)[0] = v.u[0];
    reinterpret_cast<uint4*>(h + p)[1] = v.u[1];
}

extern "C" {
// Y[N, out] (32-bit) = X[N, in] W[out, in]^T, both 8-bit, by cuBLAS
int mul8(const void* X, const void* W, void* Y, int N, int in, int out, cudaStream_t s) {
    static cublasHandle_t handle = [] { cublasHandle_t h = nullptr; cublasCreate(&h); return h; }();
    const int one = 1, zero = 0;
    if (cublasSetStream(handle, s)) return -1;
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, out, N, in, &one, W, CUDA_R_8I, in, X, CUDA_R_8I, in, &zero, Y, CUDA_R_32I, out,
                        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
int norm8(const void* h, const void* w, void* q, void* t, int N, float eps, cudaStream_t s) {
    norm8_k<<<N, 64, 0, s>>>((const bf16*)h, (const float*)w, (int8_t*)q, (float*)t, eps);
    return cudaGetLastError();
}
int swiglu8(const void* Y, const void* t, const void* rg, const void* ru, void* q, void* td, int N, cudaStream_t s) {
    swiglu8_k<<<N, THREADS, 0, s>>>((const int*)Y, (const float*)t, (const float*)rg, (const float*)ru, (int8_t*)q, (float*)td);
    return cudaGetLastError();
}
int add8(void* h, const void* Y, const void* t, const void* r, int N, cudaStream_t s) {
    add8_k<<<N, 64, 0, s>>>((bf16*)h, (const int*)Y, (const float*)t, (const float*)r);
    return cudaGetLastError();
}
}
