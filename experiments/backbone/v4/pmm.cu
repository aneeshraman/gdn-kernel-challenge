// The prefill's matrix multiply:  Y[t, o] = sum_i W[o, i] X[t, i],  thousands of tokens t, bf16, on Tensor Cores.
//
// A block computes a tile of 128 tokens x 128 outputs, 4 warps of 64 x 64 whose sums stay in registers. It walks over the
// inputs 32 at a time through two shared-memory buffers: while buffer A is being multiplied, B is filled from registers
// loaded one step earlier, and the loads for the step after that are already on their way. So the Tensor Cores never wait
// for memory. Two blocks fit on a processor, so one computes while the other starts up or writes its results.
//
// The steps around the multiply happen on the way in and out, instead of as separate passes over main memory:
//   in   RMSNorm of X: its per-input weights are already multiplied into W, and the 1/rms factor multiplies the result. The
//        sums of squares (ssq, 8 parts per token) were left behind by the multiply that last updated the residual stream.
//   out  plain | SwiGLU (outputs come as 8 gates, then the 8 matching "up" values) | add to the residual stream, leave ssq
#include <cuda_bf16.h>
#include <stdint.h>
using bf16 = __nv_bfloat16;
enum { PLAIN, SWIGLU, RESIDUAL };
#ifndef MT
#define MT 128
#endif
constexpr int NT = 128, KT = 32, KS = KT + 8, THREADS = MT, LX = MT * 4 / THREADS, LW = NT * 4 / THREADS;            // tile sizes; row stride with padding against bank conflicts

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ uint32_t two(const bf16* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }

#ifndef AHEAD
#define AHEAD 2
#endif
#ifndef STAGGER
#define STAGGER 1
#endif
struct Buf { bf16 X[MT][KS], W[NT][KS]; };
constexpr int SHARED = 2 * sizeof(Buf) + MT * sizeof(float);      
extern __shared__ __align__(16) char shared_mem[];

template <int OUT, bool NORM>
__global__ void __launch_bounds__(THREADS) pmm_k(const bf16* __restrict__ X, int xs, const bf16* __restrict__ W, float* __restrict__ ssq,
                                             bf16* __restrict__ Y, int ys, int N, int O, int I, int tiles_o, float eps) {
    Buf* buf = reinterpret_cast<Buf*>(shared_mem);
    float* rms = reinterpret_cast<float*>(buf + 2);
    const int t = threadIdx.x, w = t / 32, l = t % 32, g = l >> 2, j = l & 3;
    const int t0 = blockIdx.x / tiles_o * MT, o0 = blockIdx.x % tiles_o * NT, wm = (w >> 1) * 64, wn = (w & 1) * 64;
    // Loading: 4 neighbouring lanes read one row's 32 inputs, so that a warp touches 8 cache lines per load instead of 32.
    // Load i of thread t takes quarter t % 4 of token row THREADS/4 i + t/4 (and the same of the weight rows).
    const int part = t & 3, quad = t >> 2;
    const uint4 *xp[LX], *wp[LW];
    #pragma unroll
    for (int i = 0; i < LX; ++i) xp[i] = t0 + THREADS / 4 * i + quad < N ? reinterpret_cast<const uint4*>(X + (size_t)(t0 + THREADS / 4 * i + quad) * xs) + part : nullptr;
    #pragma unroll
    for (int i = 0; i < LW; ++i) wp[i] = o0 + THREADS / 4 * i + quad < O ? reinterpret_cast<const uint4*>(W + (size_t)(o0 + THREADS / 4 * i + quad) * I) + part : nullptr;
    struct Regs { uint4 x[LX], w[LW]; } next[2];                     // the pieces for steps n+1 and n+2
    auto fetch = [&](Regs& r, int k) {
#ifdef PURE                                                        // speed limit: no loads from memory, wrong results
        return;
#endif
        if (k >= I) return;
        #pragma unroll
        for (int i = 0; i < LX; ++i) r.x[i] = xp[i] ? xp[i][k / 8] : make_uint4(0, 0, 0, 0);
        #pragma unroll
        for (int i = 0; i < LW; ++i) r.w[i] = wp[i] ? wp[i][k / 8] : make_uint4(0, 0, 0, 0);
    };
    auto stage = [&](Buf& b, const Regs& r) {
#ifdef PURE
        return;
#endif
        #pragma unroll
        for (int i = 0; i < LX; ++i) reinterpret_cast<uint4*>(b.X[THREADS / 4 * i + quad])[part] = r.x[i];
        #pragma unroll
        for (int i = 0; i < LW; ++i) reinterpret_cast<uint4*>(b.W[THREADS / 4 * i + quad])[part] = r.w[i];
    };
    float acc[4][8][4] = {};                                       // [16 tokens][8 outputs]: this lane's 4 of 128 sums
    auto multiply = [&](const Buf& b) {
        #pragma unroll
        for (int kk = 0; kk < KT; kk += 16) {
            uint32_t r[8][2];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const bf16* p = &b.W[wn + 8 * n + g][kk + 2 * j];
                r[n][0] = two(p);
                r[n][1] = two(p + 8);
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const bf16 *p = &b.X[wm + 16 * m + g][kk + 2 * j], *q = &b.X[wm + 16 * m + g + 8][kk + 2 * j];
                const uint32_t a[4] = {two(p), two(q), two(p + 8), two(q + 8)};
                #pragma unroll
                for (int n = 0; n < 8; ++n) mma(acc[m][n], a, r[n]);
            }
        }
    };
    // step n: multiply buffer n % 2, fill the other one for step n + 1, and send off the loads for step n + 1 + AHEAD
    fetch(next[0], 0);
    if (AHEAD == 2) fetch(next[1], KT);
    stage(buf[0], next[0]);
    fetch(next[AHEAD == 2 ? 0 : 1], AHEAD * KT);
    for (int k = 0; k < I; k += 2 * KT) {
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            const int at = k + f * KT;
            __syncthreads();
            Regs& r = next[f ^ 1];
            // two warps share a Tensor Core: one refills while the other multiplies
            if (!STAGGER || w < THREADS / 64) {
                if (at + KT < I) stage(buf[f ^ 1], r);
                fetch(AHEAD == 2 ? r : next[f], at + (1 + AHEAD) * KT);
                multiply(buf[f]);
            } else {
                multiply(buf[f]);
                if (at + KT < I) stage(buf[f ^ 1], r);
                fetch(AHEAD == 2 ? r : next[f], at + (1 + AHEAD) * KT);
            }
        }
    }
    if (NORM) {                                                    // each row's sum of squares comes in 8 parts
        float s2 = 0.f;
        if (t0 + t < N)
            #pragma unroll
            for (int i = 0; i < 2; ++i) { const float4 v = reinterpret_cast<const float4*>(ssq + (size_t)(t0 + t) * 8)[i]; s2 += v.x + v.y + v.z + v.w; }
        rms[t] = rsqrtf(s2 / I + eps);
        __syncthreads();
    }
    float sq[8] = {};
    __nv_bfloat162 old[4][2][8];                                   // the residual stream so far: all loads go out before the first is used
    if (OUT == RESIDUAL)
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            const int tok = t0 + wm + 8 * (i >> 3) + g;
            if (tok < N) old[i >> 4][(i >> 3) & 1][i & 7] = *reinterpret_cast<const __nv_bfloat162*>(Y + (size_t)tok * ys + o0 + wn + 8 * (i & 7) + 2 * j);
        }
    #pragma unroll
    for (int m = 0; m < 4; ++m)
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tok = wm + 16 * m + 8 * h + g;
            if (t0 + tok >= N) continue;
            const float r = NORM ? rms[tok] : 1.f;
            bf16* y = Y + (size_t)(t0 + tok) * ys;
            if (OUT == SWIGLU) {
                #pragma unroll
                for (int n = 0; n < 8; n += 2) {
                    const float *a = acc[m][n] + 2 * h, *u = acc[m][n + 1] + 2 * h;
                    *reinterpret_cast<__nv_bfloat162*>(y + (o0 + wn) / 2 + 4 * n + 2 * j) =
                        __floats2bfloat162_rn(silu(a[0] * r) * (u[0] * r), silu(a[1] * r) * (u[1] * r));
                }
            } else {
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const int o = o0 + wn + 8 * n + 2 * j;
                    if (o >= O) continue;
                    __nv_bfloat162 v = __floats2bfloat162_rn(acc[m][n][2 * h] * r, acc[m][n][2 * h + 1] * r);
                    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(y + o);
                    if (OUT == RESIDUAL) {
                        const float2 a = __bfloat1622float2(v), c = __bfloat1622float2(old[m][h][n]);
                        v = __floats2bfloat162_rn(a.x + c.x, a.y + c.y);
                        const float2 z = __bfloat1622float2(v);
                        sq[2 * m + h] += z.x * z.x + z.y * z.y;
                    }
                    *p = v;
                }
            }
        }
    if (OUT == RESIDUAL) {                                         // sums of squares of the new rows, for the next RMSNorm
        __shared__ float part_sq[2][64][4];
        #pragma unroll
        for (int i = 0; i < 8; ++i) sq[i] = ((sq[i] + __shfl_xor_sync(0xffffffffu, sq[i], 1)));
        #pragma unroll
        for (int i = 0; i < 8; ++i) sq[i] += __shfl_xor_sync(0xffffffffu, sq[i], 2);
        if (j == 0)
            #pragma unroll
            for (int i = 0; i < 8; ++i) part_sq[w & 1][wm + 8 * i + g - wm][w >> 1] = sq[i];
        __syncthreads();
        if (t0 + t < N) ssq[(size_t)(t0 + t) * 8 + o0 / NT] = part_sq[0][t % 64][t / 64] + part_sq[1][t % 64][t / 64];
    }
}

template <int OUT, bool NORM>
static int run(const void* X, int xs, const void* W, void* ssq, void* Y, int ys, int N, int O, int I, float eps, cudaStream_t s) {
    static const cudaError_t opt = cudaFuncSetAttribute(pmm_k<OUT, NORM>, cudaFuncAttributeMaxDynamicSharedMemorySize, SHARED);
    if (opt) return opt;
    const int to = (O + NT - 1) / NT;
    pmm_k<OUT, NORM><<<(N + MT - 1) / MT * to, THREADS, SHARED, s>>>((const bf16*)X, xs, (const bf16*)W, (float*)ssq, (bf16*)Y, ys, N, O, I, to, eps);
    return cudaGetLastError();
}

extern "C" int pmm(int out, const void* X, int xs, const void* W, void* ssq, void* Y, int ys, int N, int O, int I, float eps, cudaStream_t s) {
    if (N <= 0) return 0;
    if (out == PLAIN) return run<PLAIN, true>(X, xs, W, ssq, Y, ys, N, O, I, eps, s);
    if (out == SWIGLU) return run<SWIGLU, true>(X, xs, W, ssq, Y, ys, N, O, I, eps, s);
    if (out == RESIDUAL) return run<RESIDUAL, false>(X, xs, W, ssq, Y, ys, N, O, I, eps, s);
    return 1;
}

// ssq for a fresh residual stream (the token embeddings)
__global__ void __launch_bounds__(256) ssq_k(const bf16* __restrict__ h, float* __restrict__ ssq) {
    const int t = threadIdx.x, w = t / 32;
    const uint4 v[1] = {reinterpret_cast<const uint4*>(h + (size_t)blockIdx.x * 2048)[t]};
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { const float a = float(reinterpret_cast<const bf16*>(v)[i]); s += a * a; }
    #pragma unroll
    for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    if (t % 32 == 0) {                                             // warp: one row, 256 numbers = 2 of its 8 parts
        float* p = ssq + ((size_t)blockIdx.x * 2 + w / 4) * 8 + (w % 4) * 2;
        p[0] = s;
        p[1] = 0.f;
    }
}
extern "C" int ssq(const void* h, void* out, int N, cudaStream_t s) {
    ssq_k<<<(N + 1) / 2, 256, 0, s>>>((const bf16*)h, (float*)out);
    return cudaGetLastError();
}
