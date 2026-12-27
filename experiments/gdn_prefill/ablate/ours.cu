// gdn_prefill as ONE kernel, run as a two-stage pipeline. Tokens are processed 16 at a time (a chunk).
//
// Each block has W worker warps and one helper warp. While the workers apply chunk n to the state, the helper loads and
// prepares chunk n+1 (keys, queries, gates and two 16x16 matrices), so there is a single barrier per chunk.
//
// A worker owns 16 columns v of one head and keeps that slice of the TRANSPOSED state, S^T [16 v x 128 k], in registers
// for the whole sequence, in the layout the Tensor Core instruction uses for its accumulator. That is also the layout of
// its left operand, so every step runs register to register:
//     read    P^T  = S^T K^T              output  O^T = S^T Q^T + VN^T W^T
//     solve   VN^T = R^T M^T              write   S^T = cd S^T + VN^T K
//
// Chunk math (i, j = tokens of the chunk, gc = running sum of log-decays, k and q raw, rk = 1/|k|, rq = scale/|q|):
//     R_i  = beta_i (v_i - rk_i e^{gc_i} S^T k_i)
//     L_ij = beta_i rk_i rk_j (k_i.k_j) e^{gc_i-gc_j}, j < i;   M = (I + L)^-1;   vn = M R
//     o_i  = rq_i (e^{gc_i} S^T q_i + sum_{j<=i} (q_i.k_j) rk_j e^{gc_i-gc_j} vn_j)
//     S    = e^{gc_last} S + sum_j k_j rk_j e^{gc_last-gc_j} vn_j^T
#include <cuda_bf16.h>
#include <stdint.h>
using bf16 = __nv_bfloat16;
constexpr int D = 128, C = 16;

__device__ __forceinline__ uint32_t pack(float a, float b) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}
__device__ __forceinline__ uint32_t two(const bf16* p) { return *reinterpret_cast<const uint32_t*>(p); }

#ifdef PROF
__device__ unsigned prof[16];
#define MARK(i) if (id == 0 && l == 0 && (w == 0 || w == W)) { const unsigned now = clock(); prof[i] += now - last; last = now; }
#else
#define MARK(i)
#endif

struct Left { uint32_t r0, r1, r2, r3; };       // 16x16 left operand, this lane's 8 elements

// d[16x8] += left[16x16] * right[16x8]. Lane (g = lane/4, j = lane%4) holds rows g, g+8 and columns 2j, 2j+1 of d;
// the same rows and columns 2j, 2j+1, 2j+8, 2j+9 of left; rows 2j, 2j+1 (b0) and 2j+8, 2j+9 (b1), column g, of right.
__device__ __forceinline__ void mma(float (&d)[4], const Left& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.r0), "r"(a.r1), "r"(a.r2), "r"(a.r3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ Left left(const float (&x)[2][4]) {
    return {pack(x[0][0], x[0][1]), pack(x[0][2], x[0][3]), pack(x[1][0], x[1][1]), pack(x[1][2], x[1][3])};
}
// Row strides are padded so that the 8 rows one lane-group pattern touches fall into different shared-memory banks.
#ifdef NEAR
#define ROW(i) ((i) & 15)
#else
#define ROW(i) (i)
#endif
constexpr int KS = D + 8, MS = C + 8;

struct alignas(16) Shared {                                    // one chunk, prepared by the helper
    bf16 KQ[2][C][KS];                                // [0] = q, [1] = k
    bf16 M[C][MS], Wq[C][MS];                         // M is stored without its unit diagonal
    float BETA[C], PF[C], YF[C], EL[C], cd;           // PF = beta rk e^gc, YF = rq e^gc, EL = rk e^{gc_last-gc}
};

template <int W>                                      // worker warps per block; a head is split over 8/W blocks
__global__ void __launch_bounds__(32 * (W + 1)) gdn_prefill_k(
    const bf16* __restrict__ qkv, const bf16* __restrict__ a, const bf16* __restrict__ b, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, float* __restrict__ state, bf16* __restrict__ out, int T, int heads) {
    constexpr int PARTS = 8 / W;
    __shared__ Shared sh[2];

    const int id = blockIdx.x, part = id % PARTS, hid = id / PARTS, seq = hid / heads, h = hid % heads;
    const int w = threadIdx.x / 32, l = threadIdx.x % 32, g = l >> 2, j = l & 3;
    const size_t row = (size_t)3 * heads * D;
    const bf16* x = qkv + (size_t)seq * T * row + h * D;

#ifdef PROF
    unsigned last = clock();
#endif
    if (w == W) {
        // ------------------------------------------------------------------------------------------------ helper
        __shared__ float L[C][C], RK[C], RQ[C], GC[C];
        const int e16 = l & 15;
        const bool isk = l >= 16;
        const float rate = expf(A_log[h]), bias = dt_bias[h];
        const bf16* ab = (isk ? b : a) + (size_t)seq * T * heads + h;
        const uint4* src = reinterpret_cast<const uint4*>(x + (isk ? heads * D : 0)) + e16;
        uint4 n[C];                                                // q (lanes 0-15) or k (16-31) of the next chunk
        bf16 nab;
        auto fetch = [&](int c0) {
            #pragma unroll
            for (int i = 0; i < C; ++i) n[i] = src[(size_t)ROW(min(c0 + i, T - 1)) * (row / 8)];
            nab = ab[(size_t)ROW(min(c0 + e16, T - 1)) * heads];
        };
        auto prepare = [&](Shared& s, int c0) {
            float x2[C];
            #pragma unroll
            for (int i = 0; i < C; ++i) {
                reinterpret_cast<uint4*>(s.KQ[isk][i])[e16] = n[i];
                const bf16* e = reinterpret_cast<const bf16*>(&n[i]);
                x2[i] = 0.f;
                #pragma unroll
                for (int m = 0; m < 8; ++m) x2[i] = fmaf(float(e[m]), float(e[m]), x2[i]);
            }
            MARK(11)
            const float gate = float(nab);
            const bool in = c0 + e16 < T;
            fetch(c0 + C);
            // sum each token's 16 partial squares; lane i ends up with the total of token i (15 shuffles instead of 64)
            #pragma unroll
            for (int d = 8; d; d >>= 1) {
                const bool up = e16 & d;
                #pragma unroll
                for (int i = 0; i < d; ++i) {
                    const float mine = up ? x2[i + d] : x2[i], other = up ? x2[i] : x2[i + d];
                    x2[i] = mine + __shfl_xor_sync(0xffffffffu, other, d);
                }
            }
            MARK(7)
            const float rn = rsqrtf(x2[0] + 1e-6f);
            float gc = 0.f;
            if (isk) {
                RK[e16] = rn;
                s.BETA[e16] = in ? 1.f / (1.f + expf(-gate)) : 0.f;
            } else {
                RQ[e16] = rn * 0.08838834764831845f;               // 128^-0.5
                const float at = gate + bias;
                gc = in ? -rate * (at > 20.f ? at : log1pf(expf(at))) : 0.f;
            }
            #pragma unroll
            for (int d = 1; d < 16; d <<= 1) {                     // running sum over lanes 0-15
                const float y = __shfl_up_sync(0xffffffffu, gc, d);
                if (e16 >= d) gc += y;
            }
            if (!isk) GC[e16] = gc;
            __syncwarp();

            MARK(8)
            float kkt[2][4] = {}, qkt[2][4] = {};                  // K K^T and Q K^T: rows g, g+8, columns 8u + 2j + {0,1}
            #pragma unroll
            for (int bl = 0; bl < 8; ++bl) {
                const int e = 16 * bl + 2 * j;
                const bf16 *q0 = s.KQ[0][g] + e, *q1 = s.KQ[0][g + 8] + e, *k0 = s.KQ[1][g] + e, *k1 = s.KQ[1][g + 8] + e;
                const Left ka = {two(k0), two(k1), two(k0 + 8), two(k1 + 8)};
                const Left qa = {two(q0), two(q1), two(q0 + 8), two(q1 + 8)};
                mma(kkt[0], ka, ka.r0, ka.r2);                     // the right operand K^T has the same elements
                mma(kkt[1], ka, ka.r1, ka.r3);
                mma(qkt[0], qa, ka.r0, ka.r2);
                mma(qkt[1], qa, ka.r1, ka.r3);
            }
            MARK(9)
            float rk[4], gcc[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = (i >> 1) * 8 + 2 * j + (i & 1);
                rk[i] = RK[c];
                gcc[i] = GC[c];
            }
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int r = g + 8 * m;
                const float gr = GC[r], br = s.BETA[r] * RK[r], rq = RQ[r];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int c = (i >> 1) * 8 + 2 * j + (i & 1);
                    const float f = c <= r ? rk[i] * expf(gr - gcc[i]) : 0.f;
                    L[r][c] = br * f * kkt[i >> 1][2 * m + (i & 1)];
                    s.Wq[r][c] = bf16(rq * f * qkt[i >> 1][2 * m + (i & 1)]);
                }
            }
            MARK(10)
            const float gl = GC[C - 1], gm = GC[e16], ex = expf(gm);
            if (isk) {
                s.EL[e16] = RK[e16] * expf(gl - gm);
                if (l == 31) s.cd = ex;
            } else {
                s.PF[e16] = s.BETA[e16] * RK[e16] * ex;
                s.YF[e16] = RQ[e16] * ex;
            }
            __syncwarp();
#ifndef NOSOLVE
            if (!isk) {                                            // lane i solves for column i of M = (I + L)^-1
                float m[C];
                #pragma unroll
                for (int i = 0; i < C; ++i) m[i] = i == e16 ? 1.f : 0.f;
                #pragma unroll
                for (int c = 0; c < C - 1; ++c)
                    #pragma unroll
                    for (int r = c + 1; r < C; ++r) m[r] -= L[r][c] * m[c];
                #pragma unroll
                for (int i = 0; i < C; ++i) s.M[i][e16] = bf16(i == e16 ? 0.f : m[i]);
            }
#endif
        };
        fetch(0);
        prepare(sh[0], 0);
        int f = 0;
        for (int c0 = 0; c0 < T; c0 += C) {
            MARK(1)
            __syncthreads();
            MARK(0)
            f ^= 1;
#ifndef NOHELP
            if (c0 + C < T) prepare(sh[f], c0 + C);
#endif
        }
        return;
    }

    // ---------------------------------------------------------------------------------------------------- worker
    const int v0 = (part * W + w) * 16 + g;
    const bf16* xv = x + 2 * heads * D + v0;
    bf16* o = out + ((size_t)seq * T * heads + h) * D + v0;
    float s[8][2][4];                                              // the state: k = 16 bl + 8 u + 2j + {0,1}, v = v0, v0 + 8
    #pragma unroll
    for (int i = 0; i < 64; ++i) s[i >> 3][(i >> 2) & 1][i & 3] = 0.f;

    // Values of the next chunk, loaded one chunk early. They stay raw: converting them here would wait for each load.
    // Tokens past the end re-read the last one; their beta is 0, so they have no effect.
    bf16 nv[2][4];
    auto fetch = [&](int c0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok = c0 + (i >> 2) * 8 + 2 * j + (i & 1);
            nv[i >> 2][i & 3] = xv[ROW(min(tok, T - 1)) * row + ((i & 2) ? 8 : 0)];
        }
    };
    fetch(0);
    int f = 0;
    for (int c0 = 0; c0 < T; c0 += C, f ^= 1) {
        MARK(3)
        __syncthreads();
        MARK(2)
        const Shared& c = sh[f];
        float vn[2][4], up[2][4], p[2][4] = {}, y[2][4] = {};
        #pragma unroll
        for (int i = 0; i < 8; ++i) vn[i >> 2][i & 3] = float(nv[i >> 2][i & 3]) * c.BETA[(i >> 2) * 8 + 2 * j + (i & 1)];
        MARK(12)
        fetch(c0 + C);
        MARK(13)
        #pragma unroll
        for (int bl = 0; bl < 8; ++bl) {                           // read the old state with every k and q of the chunk
            const Left sl = left(s[bl]);
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const bf16 *qb = c.KQ[0][8 * u + g] + 16 * bl + 2 * j, *kb = c.KQ[1][8 * u + g] + 16 * bl + 2 * j;
                mma(p[u], sl, two(kb), two(kb + 8));
                mma(y[u], sl, two(qb), two(qb + 8));
            }
        }
        MARK(4)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok = (i >> 2) * 8 + 2 * j + (i & 1);
            vn[i >> 2][i & 3] -= c.PF[tok] * p[i >> 2][i & 3];
            y[i >> 2][i & 3] *= c.YF[tok];
        }
        const Left rl = left(vn);
        #pragma unroll
        for (int u = 0; u < 2; ++u) mma(vn[u], rl, two(c.M[8 * u + g] + 2 * j), two(c.M[8 * u + g] + 2 * j + 8));
        const Left vl = left(vn);
        #pragma unroll
        for (int u = 0; u < 2; ++u) mma(y[u], vl, two(c.Wq[8 * u + g] + 2 * j), two(c.Wq[8 * u + g] + 2 * j + 8));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok = (i >> 2) * 8 + 2 * j + (i & 1);
#ifndef NOSTORE
            if (c0 + tok < T) o[(size_t)(c0 + tok) * heads * D + ((i & 2) ? 8 : 0)] = bf16(y[i >> 2][i & 3]);
#endif
            up[i >> 2][i & 3] = vn[i >> 2][i & 3] * c.EL[tok];
        }
        MARK(5)
        const Left ul = left(up);
        const float cd = c.cd;
        #pragma unroll
        for (int bl = 0; bl < 8; ++bl)
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) s[bl][u][e] *= cd;
                // right operand K: token pairs 2j, 2j+1 and 2j+8, 2j+9 of column k
                const uint16_t* kb = reinterpret_cast<const uint16_t*>(c.KQ[1][2 * j]) + 16 * bl + 8 * u + g;
                mma(s[bl][u], ul, kb[0] | (uint32_t)kb[KS] << 16, kb[8 * KS] | (uint32_t)kb[9 * KS] << 16);
            }
        MARK(6)
    }
    float* so = state + (size_t)hid * D * D + v0;
    #pragma unroll
    for (int i = 0; i < 64; ++i)
        so[((i >> 2) * 8 + 2 * j + (i & 1)) * D + ((i & 2) ? 8 : 0)] = s[i >> 3][(i >> 2) & 1][i & 3];
}

extern "C" int launch(int warps, const bf16* qkv, const bf16* a, const bf16* b, const float* A_log, const float* dt_bias,
                      float* state, bf16* o, int B, int T, int heads, cudaStream_t stream) {
    if (B <= 0 || T <= 0) return 0;
    const int n = B * heads * (8 / warps);
    if (warps == 1) gdn_prefill_k<1><<<n, 64, 0, stream>>>(qkv, a, b, A_log, dt_bias, state, o, T, heads);
    if (warps == 2) gdn_prefill_k<2><<<n, 96, 0, stream>>>(qkv, a, b, A_log, dt_bias, state, o, T, heads);
    if (warps == 4) gdn_prefill_k<4><<<n, 160, 0, stream>>>(qkv, a, b, A_log, dt_bias, state, o, T, heads);
    if (warps == 8) gdn_prefill_k<8><<<n, 288, 0, stream>>>(qkv, a, b, A_log, dt_bias, state, o, T, heads);
    return cudaGetLastError();
}
#ifdef PROF
extern "C" void prof_get(unsigned* h, int clear) {
    if (clear) { unsigned z[16] = {}; cudaMemcpyToSymbol(prof, z, sizeof z); }
    else cudaMemcpyFromSymbol(h, prof, sizeof(unsigned) * 16);
}
#endif
