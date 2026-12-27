// Attention for one new token per sequence. Cached keys and values are 8-bit with one fp16 scale per 32 numbers: reading
// them is nearly all of the work, so half the bytes is almost half the time.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
using bf16 = __nv_bfloat16;
constexpr int SEG = 64;                                            // cached positions per block
struct Part { float peak[4], total[4]; };
union V8 { uint4 u; bf16 e[8]; __device__ V8() {} };

// this lane's 8 of 256 numbers -> 8-bit integers; 4 lanes share a scale
__device__ __forceinline__ void put8(const float (&f)[8], int8_t* data, __half* scale) {
    const int l = threadIdx.x % 32;
    float m = 1e-12f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(f[i]));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    const __half sc = __float2half(m * (1.f / 127));
    const float inv = 1.f / fmaxf(__half2float(sc), 1e-7f);
    uint32_t o[2] = {};
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i >> 2] |= (uint32_t)(max(-127, min(127, __float2int_rn(f[i] * inv))) & 0xff) << (8 * (i & 3));
    reinterpret_cast<uint2*>(data)[l] = make_uint2(o[0], o[1]);
    if ((l & 3) == 0) scale[l >> 2] = sc;
}
__device__ __forceinline__ void get8(float (&f)[8], const int8_t* data) {
    const uint2 v = reinterpret_cast<const uint2*>(data)[threadIdx.x % 32];
    #pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = float((int8_t)((i < 4 ? v.x : v.y) >> (8 * (i & 3))));
}

// after a prefill: bf16 [rows, 256] -> 8-bit
__global__ void __launch_bounds__(128) to8_k(const bf16* __restrict__ x, int8_t* __restrict__ data, __half* __restrict__ scale, int rows, int T, int cap) {
    const size_t r = (size_t)blockIdx.x * 4 + threadIdx.x / 32, row = r / T * cap + r % T;          // the caches have room for cap positions
    if (r >= rows) return;
    V8 v;
    v.u = reinterpret_cast<const uint4*>(x + row * 256)[threadIdx.x % 32];
    float f[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = float(v.e[i]);
    put8(f, data + row * 256, scale + row * 8);
}

// one warp per 256-vector: 8 queries, 2 keys (RMSNorm, then RoPE on the first 64 numbers) and 2 values
__global__ void __launch_bounds__(384) attn_in8_k(const bf16* __restrict__ q, int stride, const float* __restrict__ qw, const float* __restrict__ kw,
                                                  const float2* __restrict__ cs, bf16* __restrict__ Q, int8_t* __restrict__ K, __half* __restrict__ KS,
                                                  int8_t* __restrict__ V, __half* __restrict__ VS, const int* __restrict__ pos_dev, int cap, float eps) {
    const int seq = blockIdx.x, w = threadIdx.x / 32, l = threadIdx.x % 32, pos = *pos_dev;
    V8 v;
    v.u = reinterpret_cast<const uint4*>(q + (size_t)seq * stride + (w < 8 ? w * 512 : 4096 + (w - 8) * 256))[l];
    float f[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = float(v.e[i]);
    if (w < 10) {
        float ss = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) ss = fmaf(f[i], f[i], ss);
        #pragma unroll
        for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
        const float r = rsqrtf(ss * (1.f / 256) + eps);
        const float* n = (w < 8 ? qw : kw) + l * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            f[i] = float(bf16(f[i] * r * n[i]));
            const float other = __shfl_xor_sync(0xffffffffu, f[i], 4);
            if (l < 8) {
                const float2 c = cs[pos * 32 + (l & 3) * 8 + i];
                f[i] = l < 4 ? f[i] * c.x - other * c.y : f[i] * c.x + other * c.y;
            }
        }
    }
    if (w < 8) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) v.e[i] = bf16(f[i]);
        reinterpret_cast<uint4*>(Q + ((size_t)seq * 8 + w) * 256)[l] = v.u;
    } else {
        const size_t at = ((size_t)seq * 2 + (w & 1)) * cap + pos;
        if (w < 10) put8(f, K + at * 256, KS + at * 8);
        else put8(f, V + at * 256, VS + at * 8);
    }
}

// A block takes one (sequence, kv head, segment); 4 query heads share the kv head. It computes the 4 x SEG scores, then the
// softmax-weighted sum of the values relative to its own largest score. combine_k rescales the segments and adds them up.
__global__ void __launch_bounds__(128) attn1_k(const bf16* __restrict__ Q, const int8_t* __restrict__ K, const __half* __restrict__ KS,
                                               const int8_t* __restrict__ V, const __half* __restrict__ VS, const int* __restrict__ pos_dev,
                                               Part* __restrict__ parts, float4* __restrict__ sums, int cap, int segs) {
    __shared__ float S[SEG][4], peak[4], total[4];
    const int id = blockIdx.x, seg = id % segs, bk = id / segs, len = *pos_dev + 1, base = seg * SEG;
    if (base >= len) return;
    const int t = threadIdx.x, w = t / 32, l = t % 32, n = min(SEG, len - base);
    const size_t at = (size_t)bk * cap + base;
    float qf[4][8];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        V8 v;
        v.u = reinterpret_cast<const uint4*>(Q + (size_t)(bk / 2 * 8 + (bk & 1) * 4 + h) * 256)[l];
        #pragma unroll
        for (int i = 0; i < 8; ++i) qf[h][i] = float(v.e[i]);
    }
    for (int i = w; i < n; i += 4) {                               // warp w: positions w, w + 4, ...
        float k[8], s[4] = {};
        get8(k, K + (at + i) * 256);
        const float sc = __half2float(KS[(at + i) * 8 + (l >> 2)]) * 0.0625f;                      // 256^-0.5
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) s[h] = fmaf(k[e], qf[h][e], s[h]);
            s[h] *= sc;
        }
        // sum 4 numbers over 32 lanes with 7 shuffles instead of 20: lane l ends up holding head l % 4
        #pragma unroll
        for (int d = 2; d; d >>= 1) {
            const bool up = l & d;
            #pragma unroll
            for (int h = 0; h < d; ++h) {
                const float mine = up ? s[h + d] : s[h], other = up ? s[h] : s[h + d];
                s[h] = mine + __shfl_xor_sync(0xffffffffu, other, d);
            }
        }
        #pragma unroll
        for (int d = 16; d >= 4; d >>= 1) s[0] += __shfl_xor_sync(0xffffffffu, s[0], d);
        if (l < 4) S[i][l] = s[0];
    }
    __syncthreads();
    if (t < 4) {
        float m = -INFINITY, z = 0.f;
        for (int i = 0; i < n; ++i) m = fmaxf(m, S[i][t]);
        for (int i = 0; i < n; ++i) z += S[i][t] = expf(S[i][t] - m);
        parts[id].peak[t] = m;
        parts[id].total[t] = z;
    }
    __syncthreads();
    float2 o[4] = {};                                              // thread t: columns 2t, 2t + 1
    for (int i = 0; i < n; ++i) {
        const uint16_t v = *reinterpret_cast<const uint16_t*>(V + (at + i) * 256 + 2 * t);
        const float sc = __half2float(VS[(at + i) * 8 + (t >> 4)]), x = sc * float((int8_t)(v & 0xff)), y = sc * float((int8_t)(v >> 8));
        #pragma unroll
        for (int h = 0; h < 4; ++h) { o[h].x = fmaf(S[i][h], x, o[h].x); o[h].y = fmaf(S[i][h], y, o[h].y); }
    }
    float4* out = sums + (size_t)id * 256 + 2 * t;                 // [segment][column][head]
    out[0] = make_float4(o[0].x, o[1].x, o[2].x, o[3].x);
    out[1] = make_float4(o[0].y, o[1].y, o[2].y, o[3].y);
}

__global__ void __launch_bounds__(256) combine_k(const Part* __restrict__ parts, const float4* __restrict__ sums, const int* __restrict__ pos_dev,
                                                 const bf16* __restrict__ gate, int stride, bf16* __restrict__ Y, int segs) {
    __shared__ float m[4], z[4];
    const int bk = blockIdx.x, t = threadIdx.x, n = *pos_dev / SEG + 1;
    const Part* p = parts + (size_t)bk * segs;
    if (t < 4) {
        float a = -INFINITY, b = 0.f;
        for (int s = 0; s < n; ++s) a = fmaxf(a, p[s].peak[t]);
        for (int s = 0; s < n; ++s) b += expf(p[s].peak[t] - a) * p[s].total[t];
        m[t] = a;
        z[t] = b;
    }
    __syncthreads();
    float o[4] = {};
    for (int s = 0; s < n; ++s) {
        const float4 x = sums[((size_t)bk * segs + s) * 256 + t];
        const float xs[4] = {x.x, x.y, x.z, x.w};
        #pragma unroll
        for (int h = 0; h < 4; ++h) o[h] = fmaf(expf(p[s].peak[h] - m[h]), xs[h], o[h]);
    }
    const int seq = bk / 2, h0 = (bk & 1) * 4;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float g = float(gate[(size_t)seq * stride + (h0 + h) * 512 + 256 + t]);
        Y[((size_t)seq * 8 + h0 + h) * 256 + t] = bf16(o[h] / z[h] / (1.f + __expf(-g)));
    }
}
__global__ void advance_k(int* p) { ++p[0]; ++p[1]; }              // position, steps since the prefill

extern "C" {
void to8(const void* x, void* data, void* scale, int rows, int T, int cap, cudaStream_t s) {
    to8_k<<<(rows + 3) / 4, 128, 0, s>>>((const bf16*)x, (int8_t*)data, (__half*)scale, rows, T, cap);
}
void attn_step(const void* q, int stride, const void* qw, const void* kw, const void* cs, void* Q, void* K, void* KS, void* V, void* VS,
               const void* pos, void* parts, void* sums, void* Y, int B, int cap, float eps, cudaStream_t s) {
    const int segs = (cap + SEG - 1) / SEG;
    attn_in8_k<<<B, 384, 0, s>>>((const bf16*)q, stride, (const float*)qw, (const float*)kw, (const float2*)cs, (bf16*)Q, (int8_t*)K, (__half*)KS,
                                 (int8_t*)V, (__half*)VS, (const int*)pos, cap, eps);
    attn1_k<<<B * 2 * segs, 128, 0, s>>>((const bf16*)Q, (const int8_t*)K, (const __half*)KS, (const int8_t*)V, (const __half*)VS, (const int*)pos,
                                         (Part*)parts, (float4*)sums, cap, segs);
    combine_k<<<B * 2, 256, 0, s>>>((const Part*)parts, (const float4*)sums, (const int*)pos, (const bf16*)q, stride, (bf16*)Y, segs);
}
void advance(void* p, cudaStream_t s) { advance_k<<<1, 1, 0, s>>>((int*)p); }
}
