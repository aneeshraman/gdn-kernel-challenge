// The parts of Qwen3.5 between the big matrix multiplies, one pass each: RMSNorm, SwiGLU, and what surrounds attention.
#include <cuda_bf16.h>
#include <stdint.h>
using bf16 = __nv_bfloat16;

template <int E> union Vec { uint4 u4[E / 8]; bf16 e[E]; __device__ Vec() {} };
template <int E> __device__ __forceinline__ void load(Vec<E>& v, const bf16* p) {
    #pragma unroll
    for (int i = 0; i < E / 8; ++i) v.u4[i] = reinterpret_cast<const uint4*>(p)[i];
}
template <int E> __device__ __forceinline__ void store(bf16* p, const Vec<E>& v) {
    #pragma unroll
    for (int i = 0; i < E / 8; ++i) reinterpret_cast<uint4*>(p)[i] = v.u4[i];
}
__device__ __forceinline__ float warp_total(float s, int lanes) {
    for (int d = lanes >> 1; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    return s;
}

// out = h / rms(h) * w1 for rows of 1024 (w1 = 1 + weight, fp32). One warp pair per row.
__global__ void __launch_bounds__(64) norm_k(const bf16* __restrict__ h, const float* __restrict__ w1, bf16* __restrict__ out, float eps) {
    __shared__ float part[2];
    const int t = threadIdx.x, w = t / 32;
    const size_t p = (size_t)blockIdx.x * 1024 + t * 16;
    Vec<16> v, o;
    load(v, h + p);
    float f[16], ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { f[i] = float(v.e[i]); ss = fmaf(f[i], f[i], ss); }
    ss = warp_total(ss, 32);
    if (t % 32 == 0) part[w] = ss;
    __syncthreads();
    const float r = rsqrtf((part[0] + part[1]) * (1.f / 1024) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 g = reinterpret_cast<const float4*>(w1 + t * 16)[i];
        o.e[4 * i] = bf16(f[4 * i] * r * g.x);
        o.e[4 * i + 1] = bf16(f[4 * i + 1] * r * g.y);
        o.e[4 * i + 2] = bf16(f[4 * i + 2] * r * g.z);
        o.e[4 * i + 3] = bf16(f[4 * i + 3] * r * g.w);
    }
    store(out + p, o);
}

// rows of [gate (I) | up (I)] -> silu(gate) * up, written over the gate half
__global__ void __launch_bounds__(224) swiglu_k(bf16* gu, int I) {
    const size_t p = (size_t)blockIdx.x * 2 * I + blockIdx.y * 224 * 8 + threadIdx.x * 8;
    Vec<8> g, u;
    load(g, gu + p);
    load(u, gu + p + I);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float x = float(g.e[i]);
        g.e[i] = bf16(x / (1.f + __expf(-x)) * float(u.e[i]));
    }
    store(gu + p, g);
}

// One 256-vector per warp: RMSNorm (w1 = 1 + weight), then RoPE on its first 64 elements, pairs (i, i + 32).
__device__ __forceinline__ void norm_rope(Vec<8>& v, const float* w1, const float2* cs, float eps) {
    const int l = threadIdx.x % 32;
    float f[8], ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { f[i] = float(v.e[i]); ss = fmaf(f[i], f[i], ss); }
    const float r = rsqrtf(warp_total(ss, 32) * (1.f / 256) + eps);
    #pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = float(bf16(f[i] * r * w1[l * 8 + i]));
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float other = __shfl_xor_sync(0xffffffffu, f[i], 4);
        if (l < 8) {
            const float2 c = cs[(l & 3) * 8 + i];
            f[i] = l < 4 ? f[i] * c.x - other * c.y : f[i] * c.x + other * c.y;
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) v.e[i] = bf16(f[i]);
}

// Row layout of the merged attention projection: 8 x [q 256 | gate 256] | k 2 x 256 | v 2 x 256 (either part may be missing).
// K, V go to the caches [B, 2, cap, 256] at position pos0 + t; q to [B, 8, T, 256].
__global__ void __launch_bounds__(384) attn_in_k(const bf16* __restrict__ q, int q_stride, const bf16* __restrict__ kv, int kv_stride,
                                                 const float* __restrict__ qw, const float* __restrict__ kw, const float2* __restrict__ cs,
                                                 bf16* __restrict__ Q, bf16* __restrict__ K, bf16* __restrict__ V,
                                                 int T, int cap, int pos0, float eps, int B) {
    const int seq = blockIdx.x % B, t = blockIdx.x / B, w = threadIdx.x / 32, l = threadIdx.x % 32;
    const int pos = pos0 + t;
    const size_t row = blockIdx.x;
    Vec<8> v;
    if (w < 8) {
        if (!q) return;
        load(v, q + row * q_stride + w * 512 + l * 8);
        norm_rope(v, qw, cs + pos * 32, eps);
        store(Q + (((size_t)seq * 8 + w) * T + t) * 256 + l * 8, v);
    } else {
        if (!kv) return;
        const int h = w & 1;
        load(v, kv + row * kv_stride + (w - 8) * 256 + l * 8);
        if (w < 10) norm_rope(v, kw, cs + pos * 32, eps);
        store((w < 10 ? K : V) + (((size_t)seq * 2 + h) * cap + pos) * 256 + l * 8, v);
    }
}

// Y[b, t, h] = O[b, h, t] * sigmoid(gate[b, t, h])
__global__ void __launch_bounds__(256) attn_out_k(const bf16* __restrict__ O, const bf16* __restrict__ q, int q_stride, bf16* __restrict__ Y, int T, int B) {
    const int seq = blockIdx.x % B, t = blockIdx.x / B, h = threadIdx.x / 32, l = threadIdx.x % 32;
    const size_t row = blockIdx.x;
    Vec<8> o, g;
    load(o, O + (((size_t)seq * 8 + h) * T + t) * 256 + l * 8);
    load(g, q + row * q_stride + h * 512 + 256 + l * 8);
    #pragma unroll
    for (int i = 0; i < 8; ++i) o.e[i] = bf16(float(o.e[i]) / (1.f + __expf(-float(g.e[i]))));
    store(Y + (row * 8 + h) * 256 + l * 8, o);
}

extern "C" {
void row_norm(const void* h, const void* w1, void* out, int N, float eps, cudaStream_t s) {
    norm_k<<<N, 64, 0, s>>>((const bf16*)h, (const float*)w1, (bf16*)out, eps);
}
void swiglu(void* gu, int N, int I, cudaStream_t s) { swiglu_k<<<dim3(N, I / (224 * 8)), 224, 0, s>>>((bf16*)gu, I); }
void attn_in(const void* q, int q_stride, const void* kv, int kv_stride, const void* qw, const void* kw, const void* cs,
             void* Q, void* K, void* V, int B, int T, int cap, int pos0, float eps, cudaStream_t s) {
    attn_in_k<<<B * T, 384, 0, s>>>((const bf16*)q, q_stride, (const bf16*)kv, kv_stride, (const float*)qw, (const float*)kw,
                                   (const float2*)cs, (bf16*)Q, (bf16*)K, (bf16*)V, T, cap, pos0, eps, B);
}
void attn_out(const void* O, const void* q, int q_stride, void* Y, int B, int T, cudaStream_t s) {
    attn_out_k<<<B * T, 256, 0, s>>>((const bf16*)O, (const bf16*)q, q_stride, (bf16*)Y, T, B);
}
}
