// What surrounds attention in the prefill: query/key RMSNorm + RoPE and filling the caches before it, the gate after it.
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

// Row layout of the merged attention projection: 8 x [q 256 | gate 256] | k 2 x 256 | v 2 x 256 (q part optional).
// K, V go to the caches [B, 2, cap, 256] at position pos0 + t; q to [B, 8, T, 256].
__global__ void __launch_bounds__(384) attn_in_k(const bf16* __restrict__ q, int q_stride, const bf16* __restrict__ kv, int kv_stride,
                                                 const float* __restrict__ qw, const float* __restrict__ kw, const float2* __restrict__ cs,
                                                 bf16* __restrict__ Q, bf16* __restrict__ K, bf16* __restrict__ V,
                                                 int T, int cap, int pos0, float eps) {
    const int seq = blockIdx.x / T, t = blockIdx.x % T, w = threadIdx.x / 32, l = threadIdx.x % 32;
    const int pos = pos0 + t;
    const size_t row = blockIdx.x;
    Vec<8> v;
    if (w < 8) {
        if (!q) return;
        load(v, q + row * q_stride + w * 512 + l * 8);
        norm_rope(v, qw, cs + pos * 32, eps);
        store(Q + (((size_t)seq * 8 + w) * T + t) * 256 + l * 8, v);
    } else {
        const int h = w & 1;
        load(v, kv + row * kv_stride + (w - 8) * 256 + l * 8);
        if (w < 10) norm_rope(v, kw, cs + pos * 32, eps);
        store((w < 10 ? K : V) + (((size_t)seq * 2 + h) * cap + pos) * 256 + l * 8, v);
    }
}

// Y[b, t, h] = O[b, h, t] * sigmoid(gate[b, t, h])
__global__ void __launch_bounds__(256) attn_out_k(const bf16* __restrict__ O, const bf16* __restrict__ q, int q_stride, bf16* __restrict__ Y, int T) {
    const int seq = blockIdx.x / T, t = blockIdx.x % T, h = threadIdx.x / 32, l = threadIdx.x % 32;
    const size_t row = blockIdx.x;
    Vec<8> o, g;
    load(o, O + (((size_t)seq * 8 + h) * T + t) * 256 + l * 8);
    load(g, q + row * q_stride + h * 512 + 256 + l * 8);
    #pragma unroll
    for (int i = 0; i < 8; ++i) o.e[i] = bf16(float(o.e[i]) / (1.f + __expf(-float(g.e[i]))));
    store(Y + (row * 8 + h) * 256 + l * 8, o);
}

extern "C" {
void attn_in(const void* q, int q_stride, const void* kv, int kv_stride, const void* qw, const void* kw, const void* cs,
             void* Q, void* K, void* V, int B, int T, int cap, int pos0, float eps, cudaStream_t s) {
    attn_in_k<<<B * T, 384, 0, s>>>((const bf16*)q, q_stride, (const bf16*)kv, kv_stride, (const float*)qw, (const float*)kw,
                                   (const float2*)cs, (bf16*)Q, (bf16*)K, (bf16*)V, T, cap, pos0, eps);
}
void attn_out(const void* O, const void* q, int q_stride, void* Y, int B, int T, cudaStream_t s) {
    attn_out_k<<<B * T, 256, 0, s>>>((const bf16*)O, (const bf16*)q, q_stride, (bf16*)Y, T);
}
}
