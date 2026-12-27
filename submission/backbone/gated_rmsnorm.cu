// gated_rmsnorm: y = weight * x / sqrt(mean(x^2) + eps) * silu(z), rows of 128, bf16 in/out, fp32 math.
// z comes straight from an 8-bit multiply (mul8.cu): z = Z * scale[token] * R[channel].
// One pass: each lane loads its elements of x and z once, a few shuffles sum the squares of the row, and y is written.
#include <cuda_bf16.h>
#include <stdint.h>
using bf16 = __nv_bfloat16;
constexpr int D = 128;

template <int E, int WARPS>                                        // elements per lane (4 or a multiple of 8), warps per block
__global__ void __launch_bounds__(32 * WARPS) rmsnorm_k(const bf16* __restrict__ x, const int* __restrict__ z,
                                                        const float* __restrict__ scale, const float* __restrict__ R, const float* __restrict__ w, bf16* __restrict__ y, int n, float eps, int z_stride) {
    constexpr int LANES = D / E, V = E >= 8 ? 8 : 4;               // lanes per row; elements per load
    const int64_t idx = (int64_t)blockIdx.x * (32 * WARPS) + threadIdx.x;
    const int64_t row = idx / LANES;
    const int e0 = (int)(idx % LANES) * E;
    const size_t p = (size_t)(row < n ? row : n - 1) * D + e0;     // rows past the end are read as the last row, never written
    const int64_t rr = row < n ? row : n - 1;
    const size_t pz = (size_t)(rr / 16) * z_stride + (rr % 16) * D + e0;             // z sits inside the merged projection rows
    union Vec { uint4 u4[E >= 8 ? E / 8 : 1]; uint2 u2; bf16 e[E]; __device__ Vec() {} } a, o;
    const float zs = scale[rr / 16];
    float wv[E], b[E];
    if (E == 4) {
        a.u2 = *reinterpret_cast<const uint2*>(x + p);
    } else {
        #pragma unroll
        for (int i = 0; i < E / 8; ++i) {
            a.u4[i] = reinterpret_cast<const uint4*>(x + p)[i];
        }
    }
    #pragma unroll
    for (int i = 0; i < E / 4; ++i) {
        const float4 t = reinterpret_cast<const float4*>(w + e0)[i];
        wv[4 * i] = t.x; wv[4 * i + 1] = t.y; wv[4 * i + 2] = t.z; wv[4 * i + 3] = t.w;
        const int4 u = reinterpret_cast<const int4*>(z + pz)[i];
        const float4 k = reinterpret_cast<const float4*>(R + (rr % 16) * D + e0)[i];
        b[4 * i] = u.x * (zs * k.x); b[4 * i + 1] = u.y * (zs * k.y); b[4 * i + 2] = u.z * (zs * k.z); b[4 * i + 3] = u.w * (zs * k.w);
    }
    float xv[E], ss = 0.f;
    #pragma unroll
    for (int i = 0; i < E; ++i) { xv[i] = float(a.e[i]); ss = fmaf(xv[i], xv[i], ss); }
    #pragma unroll
    for (int d = LANES / 2; d; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    const float r = rsqrtf(ss * (1.f / D) + eps);
    #pragma unroll
    for (int i = 0; i < E; ++i) {
        const float g = b[i];
        o.e[i] = __float2bfloat16(wv[i] * xv[i] * r * (g / (1.f + __expf(-g))));
    }
    if (row >= n) return;
    if (E == 4) *reinterpret_cast<uint2*>(y + p) = o.u2;
    else
        #pragma unroll
        for (int i = 0; i < E / 8; ++i) reinterpret_cast<uint4*>(y + p)[i] = o.u4[i];
}
template <int E, int WARPS>
void go(const void* x, const void* z, const void* t, const void* r, const void* w, void* y, int n, float eps, int zs, cudaStream_t s) {
    constexpr int ROWS = 32 * WARPS * E / D;
    rmsnorm_k<E, WARPS><<<(n + ROWS - 1) / ROWS, 32 * WARPS, 0, s>>>((const bf16*)x, (const int*)z, (const float*)t, (const float*)r, (const float*)w, (bf16*)y, n, eps, zs);
}

extern "C" int gated_rmsnorm_launch(const void* x, const void* z, const void* t, const void* r, const void* w, void* y, int n, float eps, int zs, cudaStream_t s) {
    if (n <= 0) return 0;
    if (n >= 16384) go<16, 4>(x, z, t, r, w, y, n, eps, zs, s);              // limited by memory speed: fewer, wider accesses
    else            go<4, 8>(x, z, t, r, w, y, n, eps, zs, s);               // limited by latency: less work per lane
    return cudaGetLastError();
}
