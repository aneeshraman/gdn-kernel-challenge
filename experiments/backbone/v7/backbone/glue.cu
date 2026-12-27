// The parts of Qwen3.5 between the big matrix multiplies, one pass each: RMSNorm and what surrounds attention.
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

// The 8 numbers of one lane: bf16, or 32-bit products of an 8-bit multiply with the scales t of their row and r of their column (mul8.cu)
__device__ __forceinline__ void fetch(float (&f)[8], const bf16* p, float, const float*) {
    Vec<8> v;
    load(v, p);
    #pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = float(v.e[i]);
}
__device__ __forceinline__ void fetch(float (&f)[8], const int* p, float t, const float* r) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int4 y = reinterpret_cast<const int4*>(p)[i];
        const float4 k = reinterpret_cast<const float4*>(r)[i];
        f[4 * i] = y.x * (t * k.x); f[4 * i + 1] = y.y * (t * k.y); f[4 * i + 2] = y.z * (t * k.z); f[4 * i + 3] = y.w * (t * k.w);
    }
}
__device__ __forceinline__ void put(bf16* p, const float (&f)[8]) {
    Vec<8> v;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v.e[i] = bf16(f[i]);
    store(p, v);
}

// One 256-vector per warp: RMSNorm (w1 = 1 + weight), then RoPE on its first 64 elements, pairs (i, i + 32).
__device__ __forceinline__ void norm_rope(float (&f)[8], const float* w1, const float2* cs, float eps) {
    const int l = threadIdx.x % 32;
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(f[i], f[i], ss);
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
}

// Row layout of the merged attention projection: 8 x [q 256 | gate 256] | k 2 x 256 | v 2 x 256 (either part may be missing).
// Row n holds sequence n % B at position pos = t0 + n / B. K, V go to the caches [B, 2, cap, 256]; q to [B, 8, T, 256]; the
// gates to G [n, 8, 256] (optional).
template <class In>
__global__ void __launch_bounds__(384) attn_in_k(const In* __restrict__ q, int q_stride, const In* __restrict__ kv, int kv_stride,
                                                 const float* __restrict__ t, const float* __restrict__ r,
                                                 const float* __restrict__ qw, const float* __restrict__ kw, const float2* __restrict__ cs,
                                                 bf16* __restrict__ Q, bf16* __restrict__ K, bf16* __restrict__ V, bf16* __restrict__ G,
                                                 int T, int cap, int t0, float eps, int B) {
    const int seq = blockIdx.x % B, pos = t0 + blockIdx.x / B, w = threadIdx.x / 32, l = threadIdx.x % 32;
    const size_t row = blockIdx.x;
    const float s = t ? t[row] : 1.f;
    float f[8];
    if (w < 8) {
        if (!q) return;
        const int e = w * 512 + l * 8;
        fetch(f, q + row * q_stride + e, s, r + e);
        norm_rope(f, qw, cs + pos * 32, eps);
        put(Q + (((size_t)seq * 8 + w) * T + pos) * 256 + l * 8, f);
        if (!G) return;
        fetch(f, q + row * q_stride + e + 256, s, r + e + 256);
        put(G + (row * 8 + w) * 256 + l * 8, f);
    } else {
        if (!kv) return;
        const int h = w & 1, e = (w - 8) * 256 + l * 8;
        fetch(f, kv + row * kv_stride + e, s, r + 4096 + e);
        if (w < 10) norm_rope(f, kw, cs + pos * 32, eps);
        put((w < 10 ? K : V) + (((size_t)seq * 2 + h) * cap + pos) * 256 + l * 8, f);
    }
}

// Y[n, h] = O[seq, h, pos] * sigmoid(gate[n, h]); the gates of head h start at h * step
__global__ void __launch_bounds__(256) attn_out_k(const bf16* __restrict__ O, const bf16* __restrict__ gate, int stride, int step,
                                                  bf16* __restrict__ Y, int T, int t0, int B) {
    const int seq = blockIdx.x % B, pos = t0 + blockIdx.x / B, h = threadIdx.x / 32, l = threadIdx.x % 32;
    const size_t row = blockIdx.x;
    Vec<8> o, g;
    load(o, O + (((size_t)seq * 8 + h) * T + pos) * 256 + l * 8);
    load(g, gate + row * stride + h * step + l * 8);
    #pragma unroll
    for (int i = 0; i < 8; ++i) o.e[i] = bf16(float(o.e[i]) / (1.f + __expf(-float(g.e[i]))));
    store(Y + (row * 8 + h) * 256 + l * 8, o);
}

extern "C" {
void row_norm(const void* h, const void* w1, void* out, int N, float eps, cudaStream_t s) {
    norm_k<<<N, 64, 0, s>>>((const bf16*)h, (const float*)w1, (bf16*)out, eps);
}
void attn_in(const void* q, int q_stride, const void* kv, int kv_stride, const void* qw, const void* kw, const void* cs,
             void* Q, void* K, void* V, int B, int T, int cap, float eps, cudaStream_t s) {
    attn_in_k<bf16><<<B * T, 384, 0, s>>>((const bf16*)q, q_stride, (const bf16*)kv, kv_stride, nullptr, nullptr, (const float*)qw, (const float*)kw,
                                         (const float2*)cs, (bf16*)Q, (bf16*)K, (bf16*)V, nullptr, T, cap, 0, eps, B);
}
void attn_in8(const int* y, const float* t, const float* r, const void* qw, const void* kw, const void* cs, void* Q, void* K, void* V, void* G,
              int n, int B, int T, int cap, int t0, float eps, cudaStream_t s) {
    attn_in_k<int><<<n, 384, 0, s>>>(y, 5120, y + 4096, 5120, t, r, (const float*)qw, (const float*)kw, (const float2*)cs,
                                    (bf16*)Q, (bf16*)K, (bf16*)V, (bf16*)G, T, cap, t0, eps, B);
}
void attn_out(const void* O, const void* g, int stride, int step, void* Y, int n, int B, int T, int t0, cudaStream_t s) {
    attn_out_k<<<n, 256, 0, s>>>((const bf16*)O, (const bf16*)g, stride, step, (bf16*)Y, T, t0, B);
}
}
