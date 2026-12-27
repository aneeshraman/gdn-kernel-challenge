// gdn_prefill as ONE kernel, run as a pipeline. Tokens are processed 16 at a time (a chunk).
//
// Each block has W worker warps and P helper warps. In every period (one barrier each) the workers apply one chunk to the
// state, while the helpers prepare the next P chunks: keys, queries, gates and two 16x16 matrices. A helper takes P periods
// per chunk (load + products, build L, solve), and the helpers are staggered, so one chunk is ready every period.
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
// Here the gates come straight from an 8-bit multiply (mul8.cu): a = A * scale[token] * R[head], and b likewise with R + heads.
#include <cuda_bf16.h>
#include <stdint.h>
using bf16 = __nv_bfloat16;
constexpr int D = 128, C = 16;

__device__ __forceinline__ uint32_t pack(float a, float b) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}
__device__ __forceinline__ uint32_t two(const bf16* p) { return *reinterpret_cast<const uint32_t*>(p); }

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
constexpr int KS = D + 8, MS = C + 8;

struct alignas(16) Shared {                                    // one chunk, prepared by the helper
    bf16 KQ[2][C][KS];                                // [0] = q, [1] = k
    bf16 M[C][MS], Wq[C][MS];                         // M is stored without its unit diagonal
    float BETA[C], PF[C], YF[C], EL[C], cd;           // PF = beta rk e^gc, YF = rq e^gc, EL = rk e^{gc_last-gc}
    float L[C][C], RK[C], RQ[C], GC[C];               // used by the helper only
};

template <int W, int P>                               // worker and helper warps per block; a head is split over 8/W blocks
__global__ void __launch_bounds__(32 * (W + P)) gdn_prefill_k(
    const bf16* __restrict__ qkv, const int* __restrict__ a, const int* __restrict__ b, const float* __restrict__ scale,
    const float* __restrict__ R, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, float* __restrict__ state, bf16* __restrict__ out, int T, int heads, int ab_stride, int B, bool resume) {
    constexpr int PARTS = 8 / W;
    __shared__ Shared sh[P + 1];                                  // chunk n uses sh[n % (P + 1)]

    const int id = blockIdx.x, part = id % PARTS, hid = id / PARTS, seq = hid / heads, h = hid % heads;
    const int w = threadIdx.x / 32, l = threadIdx.x % 32, g = l >> 2, j = l & 3;
    const size_t row = (size_t)B * 3 * heads * D;                  // rows are time-major: from one token to the next
    const bf16* x = qkv + (size_t)seq * 3 * heads * D + h * D;

    const int chunks = (T + C - 1) / C;
    if (w >= W) {
        // ------------------------------------------------------------------------------------------------ helper
        const int e16 = l & 15;
        const bool isk = l >= 16;
        const float rate = expf(A_log[h]), bias = dt_bias[h];
        const int* ab = (isk ? b : a) + (size_t)seq * ab_stride + h;
        const float rab = R[(isk ? heads : 0) + h];
        const uint4* src = reinterpret_cast<const uint4*>(x + (isk ? heads * D : 0)) + e16;
        uint4 n[C];                                                // q (lanes 0-15) or k (16-31) of this helper's next chunk
        int nab;
        float ns;
        auto fetch = [&](int c0) {
            #pragma unroll
            for (int i = 0; i < C; ++i) n[i] = src[(size_t)min(c0 + i, T - 1) * (row / 8)];
            const size_t tok = (size_t)min(c0 + e16, T - 1) * B;
            nab = ab[tok * ab_stride];
            ns = scale[tok + seq];
        };
        auto prepare = [&](Shared& s, int c0) {
            #pragma unroll
            for (int i = 0; i < C; ++i) reinterpret_cast<uint4*>(s.KQ[isk][i])[e16] = n[i];
            const float gate = nab * ns * rab;
            const bool in = c0 + e16 < T;
            fetch(c0 + P * C);
            float gc = 0.f;
            if (isk) {
                s.BETA[e16] = in ? 1.f / (1.f + expf(-gate)) : 0.f;
            } else {
                const float at = gate + bias;
                gc = in ? -rate * (at > 20.f ? at : log1pf(expf(at))) : 0.f;
            }
            #pragma unroll
            for (int d = 1; d < 16; d <<= 1) {                     // running sum over lanes 0-15
                const float y = __shfl_up_sync(0xffffffffu, gc, d);
                if (e16 >= d) gc += y;
            }
            if (!isk) s.GC[e16] = gc;
            __syncwarp();

            // K K^T, Q K^T and Q Q^T (for its diagonal): rows g, g+8, columns 8u + 2j + {0,1}
            float kkt[2][4] = {}, qkt[2][4] = {}, qqt[2][4] = {};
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
                mma(qqt[0], qa, qa.r0, qa.r2);
                mma(qqt[1], qa, qa.r1, qa.r3);
            }
            if (j == g >> 1) {                                     // this lane holds two diagonal elements: |k|^2 and |q|^2
                const int e = g & 1;
                s.RK[g] = rsqrtf(kkt[0][e] + 1e-6f);
                s.RK[g + 8] = rsqrtf(kkt[1][2 + e] + 1e-6f);
                s.RQ[g] = rsqrtf(qqt[0][e] + 1e-6f) * 0.08838834764831845f;               // 128^-0.5
                s.RQ[g + 8] = rsqrtf(qqt[1][2 + e] + 1e-6f) * 0.08838834764831845f;
            }
            __syncwarp();
            if (P >= 2) __syncthreads();                           // end of this helper's first period
            float rk[4], gcc[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = (i >> 1) * 8 + 2 * j + (i & 1);
                rk[i] = s.RK[c];
                gcc[i] = s.GC[c];
            }
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int r = g + 8 * m;
                const float gr = s.GC[r], br = s.BETA[r] * s.RK[r], rq = s.RQ[r];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int c = (i >> 1) * 8 + 2 * j + (i & 1);
                    const float f = c <= r ? rk[i] * expf(gr - gcc[i]) : 0.f;
                    s.L[r][c] = br * f * kkt[i >> 1][2 * m + (i & 1)];
                    s.Wq[r][c] = bf16(rq * f * qkt[i >> 1][2 * m + (i & 1)]);
                }
            }
            const float gl = s.GC[C - 1], gm = s.GC[e16], ex = expf(gm);
            if (isk) {
                s.EL[e16] = s.RK[e16] * expf(gl - gm);
                if (l == 31) s.cd = ex;
            } else {
                s.PF[e16] = s.BETA[e16] * s.RK[e16] * ex;
                s.YF[e16] = s.RQ[e16] * ex;
            }
            __syncwarp();
            if (P >= 3) __syncthreads();                           // end of its second period
            if (!isk) {                                            // lane i solves for column i of M = (I + L)^-1
                float m[C];
                #pragma unroll
                for (int i = 0; i < C; ++i) m[i] = i == e16 ? 1.f : 0.f;
                #pragma unroll
                for (int c = 0; c < C - 1; ++c)
                    #pragma unroll
                    for (int r = c + 1; r < C; ++r) m[r] -= s.L[r][c] * m[c];
                #pragma unroll
                for (int i = 0; i < C; ++i) s.M[i][e16] = bf16(i == e16 ? 0.f : m[i]);
            }
        };
        const int me = w - W;                                      // this helper prepares chunks me, me + P, me + 2P, ...
        if (me < chunks) fetch(me * C);
        int periods = 0;
        for (; periods < me; ++periods) __syncthreads();
        for (int n = me; n < chunks; n += P, periods += P) {
            __syncthreads();
            prepare(sh[n % (P + 1)], n * C);
        }
        for (; periods < chunks + P; ++periods) __syncthreads();
        return;
    }

    // ---------------------------------------------------------------------------------------------------- worker
    const int v0 = (part * W + w) * 16 + g;
    const bf16* xv = x + 2 * heads * D + v0;
    bf16* o = out + ((size_t)seq * heads + h) * D + v0;
    float* so = state + (size_t)hid * D * D + v0;                  // resume: carry on from the state of the previous piece
    float s[8][2][4];                                              // the state: k = 16 bl + 8 u + 2j + {0,1}, v = v0, v0 + 8
    #pragma unroll
    for (int i = 0; i < 64; ++i)
        s[i >> 3][(i >> 2) & 1][i & 3] = resume ? so[((i >> 2) * 8 + 2 * j + (i & 1)) * D + ((i & 2) ? 8 : 0)] : 0.f;

    // Values of the next chunk, loaded one chunk early. They stay raw: converting them here would wait for each load.
    // Tokens past the end re-read the last one; their beta is 0, so they have no effect.
    bf16 nv[2][4];
    auto fetch = [&](int c0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok = c0 + (i >> 2) * 8 + 2 * j + (i & 1);
            nv[i >> 2][i & 3] = xv[min(tok, T - 1) * row + ((i & 2) ? 8 : 0)];
        }
    };
    fetch(0);
    #pragma unroll
    for (int i = 0; i < P; ++i) __syncthreads();                   // the first P periods fill the pipeline
    int f = 0;
    for (int c0 = 0; c0 < T; c0 += C, f = f == P ? 0 : f + 1) {
        __syncthreads();
        const Shared& c = sh[f];
        float vn[2][4], up[2][4], p[2][4] = {}, y[2][4] = {};
        #pragma unroll
        for (int i = 0; i < 8; ++i) vn[i >> 2][i & 3] = float(nv[i >> 2][i & 3]) * c.BETA[(i >> 2) * 8 + 2 * j + (i & 1)];
        fetch(c0 + C);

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
            if (c0 + tok < T) o[(size_t)(c0 + tok) * B * heads * D + ((i & 2) ? 8 : 0)] = bf16(y[i >> 2][i & 3]);
            up[i >> 2][i & 3] = vn[i >> 2][i & 3] * c.EL[tok];
        }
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
    }
    #pragma unroll
    for (int i = 0; i < 64; ++i)
        so[((i >> 2) * 8 + 2 * j + (i & 1)) * D + ((i & 2) ? 8 : 0)] = s[i >> 3][(i >> 2) & 1][i & 3];
}

extern "C" int gdn_prefill_launch(const bf16* qkv, const int* a, const int* b, const float* scale, const float* r, const float* A_log, const float* dt_bias,
                                  float* state, bf16* o, int B, int T, int heads, int ab_stride, int resume, cudaStream_t stream) {
    if (B <= 0 || T <= 0) return 0;
    static const int sms = [] { int d, n; cudaGetDevice(&d); cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d); return n; }();
    if (B * heads * 4 <= sms)    // enough processors: split each head over 4 blocks, so that a chunk takes as little time as possible
        gdn_prefill_k<2, 2><<<B * heads * 4, 32 * 4, 0, stream>>>(qkv, a, b, scale, r, A_log, dt_bias, state, o, T, heads, ab_stride, B, resume);
    else                         // otherwise 2 blocks per head, with more workers per helper (also one prompt on an L4)
        gdn_prefill_k<4, 3><<<B * heads * 2, 32 * 7, 0, stream>>>(qkv, a, b, scale, r, A_log, dt_bias, state, o, T, heads, ab_stride, B, resume);
    return cudaGetLastError();
}
