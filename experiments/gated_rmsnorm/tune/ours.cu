// gated_rmsnorm: y = weight * x / sqrt(mean(x^2) + eps) * silu(z), rows of 128, bf16 in/out, fp32 math.
// One pass: each lane loads its elements of x and z once, a few shuffles sum the squares of the row, and y is written.
#include <cuda_bf16.h>
#include <stdint.h>
using bf16 = __nv_bfloat16;
constexpr int D = 128;

template <int E, int WARPS>                                        // elements per lane (4, 8, 16) and warps per block
__global__ void __launch_bounds__(32 * WARPS) rmsnorm_k(const bf16* __restrict__ x, const bf16* __restrict__ z,
                                                        const float* __restrict__ w, bf16* __restrict__ y, int n, float eps) {
    constexpr int LANES = D / E, V = E >= 8 ? 8 : 4;               // lanes per row; elements per load
    const int64_t idx = (int64_t)blockIdx.x * (32 * WARPS) + threadIdx.x;
    const int64_t row = idx / LANES;
    const int e0 = (int)(idx % LANES) * E;
    const size_t p = (size_t)(row < n ? row : n - 1) * D + e0;     // rows past the end are read as the last row, never written
    union Vec { uint4 u4[E >= 8 ? E / 8 : 1]; uint2 u2; bf16 e[E]; __device__ Vec() {} } a, b, o;
    float wv[E];
    if (E == 4) {
        a.u2 = *reinterpret_cast<const uint2*>(x + p);
        b.u2 = *reinterpret_cast<const uint2*>(z + p);
    } else {
        #pragma unroll
        for (int i = 0; i < E / 8; ++i) {
            a.u4[i] = reinterpret_cast<const uint4*>(x + p)[i];
            b.u4[i] = reinterpret_cast<const uint4*>(z + p)[i];
        }
    }
    #pragma unroll
    for (int i = 0; i < E / 4; ++i) {
        const float4 t = reinterpret_cast<const float4*>(w + e0)[i];
        wv[4 * i] = t.x; wv[4 * i + 1] = t.y; wv[4 * i + 2] = t.z; wv[4 * i + 3] = t.w;
    }
    float xv[E], ss = 0.f;
    #pragma unroll
    for (int i = 0; i < E; ++i) { xv[i] = float(a.e[i]); ss = fmaf(xv[i], xv[i], ss); }
    #pragma unroll
    for (int d = LANES / 2; d; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    const float r = rsqrtf(ss * (1.f / D) + eps);
    #pragma unroll
    for (int i = 0; i < E; ++i) {
        const float g = float(b.e[i]);
        o.e[i] = __float2bfloat16(wv[i] * xv[i] * r * (g / (1.f + __expf(-g))));
    }
    if (row >= n) return;
    if (E == 4) *reinterpret_cast<uint2*>(y + p) = o.u2;
    else
        #pragma unroll
        for (int i = 0; i < E / 8; ++i) reinterpret_cast<uint4*>(y + p)[i] = o.u4[i];
}
// speed limit: read both inputs and write the output, no math
template <int WARPS>
__global__ void copy_k(const uint4* __restrict__ x, const uint4* __restrict__ z, uint4* __restrict__ y, size_t n) {
    const size_t i = ((size_t)blockIdx.x * (32 * WARPS) + threadIdx.x) * 2;
    if (i >= n) return;
    const uint4 a = x[i], b = z[i], c = x[i + 1], d = z[i + 1];
    y[i] = {a.x ^ b.x, a.y ^ b.y, a.z ^ b.z, a.w ^ b.w};
    y[i + 1] = {c.x ^ d.x, c.y ^ d.y, c.z ^ d.z, c.w ^ d.w};
}

template <int E, int WARPS>
void go(const void* x, const void* z, const void* w, void* y, int n, float eps, cudaStream_t s) {
    constexpr int ROWS = 32 * WARPS * E / D;
    rmsnorm_k<E, WARPS><<<(n + ROWS - 1) / ROWS, 32 * WARPS, 0, s>>>((const bf16*)x, (const bf16*)z, (const float*)w, (bf16*)y, n, eps);
}
extern "C" int launch(int v, const void* x, const void* z, const void* w, void* y, int n, float eps, cudaStream_t s) {
    if (n <= 0) return 0;
    if (v == 0) go<4, 1>(x, z, w, y, n, eps, s);
    if (v == 1) go<4, 2>(x, z, w, y, n, eps, s);
    if (v == 2) go<4, 8>(x, z, w, y, n, eps, s);
    if (v == 3) go<8, 1>(x, z, w, y, n, eps, s);
    if (v == 4) go<16, 4>(x, z, w, y, n, eps, s);
    if (v == 5) go<16, 16>(x, z, w, y, n, eps, s);
    if (v == 6) go<32, 2>(x, z, w, y, n, eps, s);
    if (v == 7) go<32, 4>(x, z, w, y, n, eps, s);
    if (v == 8) copy_k<4><<<((size_t)n * 16 + 255) / 256, 128, 0, s>>>((const uint4*)x, (const uint4*)z, (uint4*)y, (size_t)n * 16);
    return cudaGetLastError();
}
