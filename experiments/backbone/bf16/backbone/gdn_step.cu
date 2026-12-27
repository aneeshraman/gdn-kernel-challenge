// One decode step of a whole Gated DeltaNet mixer after its input projection: convolution, delta rule, gated RMSNorm.
//
// The state is the largest thing a batched decode step moves: 64 KB per head, read and written. Two changes cut that:
//  * Delayed writes. A step changes S by a fade and one rank-1 term, S <- d S + k step^T. Instead of rewriting S, the last
//    few (k, step) pairs are kept next to it with their fades,  S_true = c S + sum_i w_i k_i step_i^T,  and reads add the
//    terms back: S_true^T x = c S^T x + sum_i w_i (k_i.x) step_i. Every R-th step writes them all into S at once. This is
//    the same arithmetic, so it costs no accuracy, and S is written once in R steps instead of every step.
//  * S is kept in fp16. It is rounded only when it is written, once in R steps.
// Layers write on different steps, so that all steps take about the same time.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
using bf16 = __nv_bfloat16;
constexpr int D = 128, WARPS = 4, ROWS = 32, R = 16;

__device__ __forceinline__ float4 half4(uint2 v) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 fma4(float4 a, float b, float4 c) {
    return make_float4(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y), fmaf(a.z, b, c.z), fmaf(a.w, b, c.w));
}
__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }

// wide row: [q | k | v (6144) | z 2048 | a 16 | b 16]
__global__ void __launch_bounds__(128) gdn_step_k(
    const bf16* __restrict__ wide, int stride, uint2* __restrict__ conv, const uint2* __restrict__ conv_w, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, const float* __restrict__ norm_w, uint2* __restrict__ S, bf16* __restrict__ PK, float4* __restrict__ PS,
    float* __restrict__ CO, bf16* __restrict__ Y, const int* __restrict__ step_dev, int layer, float eps) {
    __shared__ float X[3][D], co[R + 1];
    __shared__ float4 SK[WARPS][32], SQ[WARPS][32], ST[32];
    __shared__ float KK[WARPS], QQ[WARPS], KQ[WARPS], decay_s;
    __shared__ float WK[R][D + 4];
    const int id = blockIdx.x, seq = id / 16, h = id % 16, t = threadIdx.x, w = t / 32, l = t % 32;
    const int cnt = *step_dev, slot = (cnt + layer) % R, lo = max(0, slot - cnt);                  // pending terms: lo .. slot-1
    const bool write = slot == R - 1;
    const bf16* row = wide + (size_t)seq * stride;
    S += (size_t)id * D * 32 + w * ROWS * 32 + l;
    PK += (size_t)id * R * D;
    PS += (size_t)id * R * 32;
    CO += (size_t)id * (R + 1);
    const uint2* s = S;

    // convolution: channel t of q, k and v
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int c = i * 2048 + h * D + t;
        uint2* st = conv + (size_t)seq * 6144 + c;
        const uint2 o = *st, wt = conv_w[c];
        const uint32_t x = *reinterpret_cast<const uint16_t*>(row + c);
        const uint2 n = {o.x >> 16 | o.y << 16, o.y >> 16 | x << 16};
        *st = n;
        const __nv_bfloat162 *a = reinterpret_cast<const __nv_bfloat162*>(&n), *b = reinterpret_cast<const __nv_bfloat162*>(&wt);
        const float2 a0 = __bfloat1622float2(a[0]), a1 = __bfloat1622float2(a[1]), b0 = __bfloat1622float2(b[0]), b1 = __bfloat1622float2(b[1]);
        X[i][t] = float(bf16(silu(a0.x * b0.x + a0.y * b0.y + a1.x * b1.x + a1.y * b1.y)));
    }
    if (t <= R) co[t] = CO[t];
    // read the old state early: issue the loads before waiting for the others
    uint2 e[ROWS];
    #pragma unroll
    for (int i = 0; i < ROWS; ++i) e[i] = s[i * 32];
    __syncthreads();

    float4 sk = make_float4(0.f, 0.f, 0.f, 0.f), sq = sk;
    float kk = 0.f, qq = 0.f, kq = 0.f;
    #pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        const float q = X[0][w * ROWS + i], k = X[1][w * ROWS + i];
        const float4 v = half4(e[i]);
        sk = fma4(v, k, sk);
        sq = fma4(v, q, sq);
        kk = fmaf(k, k, kk);
        qq = fmaf(q, q, qq);
        kq = fmaf(k, q, kq);
    }
    const float c = co[R];
    sk = make_float4(sk.x * c, sk.y * c, sk.z * c, sk.w * c);
    sq = make_float4(sq.x * c, sq.y * c, sq.z * c, sq.w * c);
    for (int i = w; i < slot; i += WARPS) {                        // the pending terms, shared out over the warps
        if (i < lo) continue;
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(PK + i * D + 4 * l);
        const float2 p0 = __bfloat1622float2(p[0]), p1 = __bfloat1622float2(p[1]);
        const float *k = X[1] + 4 * l, *q = X[0] + 4 * l;
        float a = p0.x * k[0] + p0.y * k[1] + p1.x * k[2] + p1.y * k[3], b = p0.x * q[0] + p0.y * q[1] + p1.x * q[2] + p1.y * q[3];
        #pragma unroll
        for (int d = 16; d; d >>= 1) { a += __shfl_xor_sync(0xffffffffu, a, d); b += __shfl_xor_sync(0xffffffffu, b, d); }
        const float4 v = PS[i * 32 + l];
        sk = fma4(v, a * co[i], sk);
        sq = fma4(v, b * co[i], sq);
    }
    SK[w][l] = sk;
    SQ[w][l] = sq;
    if (l == 0) { KK[w] = kk; QQ[w] = qq; KQ[w] = kq; }
    __syncthreads();

    if (w == 0) {
        kk = qq = kq = 0.f;
        #pragma unroll
        for (int j = 0; j < WARPS; ++j) { kk += KK[j]; qq += QQ[j]; kq += KQ[j]; }
        #pragma unroll
        for (int j = 1; j < WARPS; ++j) { sk = fma4(SK[j][l], 1.f, sk); sq = fma4(SQ[j][l], 1.f, sq); }
        const float at = float(row[8192 + h]) + dt_bias[h];
        const float decay = expf(-expf(A_log[h]) * (at > 20.f ? at : log1pf(expf(at)))), beta = 1.f / (1.f + expf(-float(row[8208 + h])));
        const float rk = rsqrtf(kk + 1e-6f), rq = rsqrtf(qq + 1e-6f) * 0.08838834764831845f;       // 128^-0.5
        const float c0 = beta * rk, c1 = -decay * rk;
        const float* v = X[2] + 4 * l;
        const float4 u = make_float4(c0 * fmaf(c1, sk.x, v[0]), c0 * fmaf(c1, sk.y, v[1]), c0 * fmaf(c1, sk.z, v[2]), c0 * fmaf(c1, sk.w, v[3]));
        ST[l] = u;
        if (l == 0) decay_s = decay;
        const float o[4] = {rq * fmaf(decay, sq.x, kq * u.x), rq * fmaf(decay, sq.y, kq * u.y), rq * fmaf(decay, sq.z, kq * u.z), rq * fmaf(decay, sq.w, kq * u.w)};
        float ss = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3];
        #pragma unroll
        for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
        const float r = rsqrtf(ss * (1.f / D) + eps);
        const bf16* z = row + 6144 + h * D + 4 * l;
        bf16* y = Y + (size_t)id * D + 4 * l;
        #pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = bf16(o[i] * r * norm_w[4 * l + i] * silu(float(z[i])));
        if (!write) {
            PS[slot * 32 + l] = u;
            const float* k = X[1] + 4 * l;
            __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(PK + slot * D + 4 * l);
            p[0] = __floats2bfloat162_rn(k[0], k[1]);
            p[1] = __floats2bfloat162_rn(k[2], k[3]);
            if (l <= R) CO[l] = l == slot ? 1.f : co[l] * decay;
        } else if (l <= R) {
            CO[l] = l == R ? 1.f : 0.f;
        }
    }
    if (!write) return;
    __syncthreads();
    // every R-th step: S = d (c S + sum_i w_i k_i step_i^T) + k step^T
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        const float f = i == slot ? 1.f : i >= lo && i < slot ? co[i] * decay_s : 0.f;
        WK[i][t] = f == 0.f ? 0.f : f * (i == slot ? X[1][t] : float(PK[i * D + t]));
    }
    float4 p[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) p[i] = i == slot ? ST[l] : i >= lo ? PS[i * 32 + l] : make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();
    const float cd = c * decay_s;
    #pragma unroll 4
    for (int i = 0; i < ROWS; ++i) {
        const float4 v = half4(s[i * 32]);
        float4 n = make_float4(v.x * cd, v.y * cd, v.z * cd, v.w * cd);
        #pragma unroll
        for (int m = 0; m < R; ++m) n = fma4(p[m], WK[m][w * ROWS + i], n);
        const __half2 a = __floats2half2_rn(n.x, n.y), b = __floats2half2_rn(n.z, n.w);
        S[i * 32] = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    }
}

extern "C" int gdn_step(const void* wide, int stride, void* conv, const void* conv_w, const void* A_log, const void* dt_bias, const void* norm_w,
                        void* S, void* PK, void* PS, void* CO, void* Y, const void* step, int layer, int B, float eps, cudaStream_t st) {
    gdn_step_k<<<B * 16, 128, 0, st>>>((const bf16*)wide, stride, (uint2*)conv, (const uint2*)conv_w, (const float*)A_log, (const float*)dt_bias,
                                      (const float*)norm_w, (uint2*)S, (bf16*)PK, (float4*)PS, (float*)CO, (bf16*)Y, (const int*)step, layer, eps);
    return cudaGetLastError();
}
