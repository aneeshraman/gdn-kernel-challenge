// gdn_prefill as ONE kernel. Tokens are processed 16 at a time; a head's state never leaves the registers until the end.
//
// A warp owns 16 columns v of one head and holds that slice of the TRANSPOSED state, S^T [16 v x 128 k], in the register
// layout the Tensor Core instruction uses for its accumulator. That is the same layout it uses for its left operand, so
//     read    P^T  = S^T K^T          (left operand = state)
//     solve   VN^T = R^T M^T          (left operand = R^T, computed in place from P^T)
//     output  O^T  = S^T Q^T + VN^T W^T
//     write   S^T  = cd S^T + VN^T K  (accumulator = state)
// all run register to register; only K, Q and the small 16x16 matrices are in shared memory.
//
// Chunk math (i, j = tokens in the chunk, gc = running sum of log-decays, k and q raw, rk = 1/|k|, rq = scale/|q|):
//     R_i  = beta_i (v_i - rk_i e^{gc_i} (S^T k_i))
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
#define MARK(i) if (id == 0 && t == 0) { const unsigned now = clock(); prof[i] += now - last; last = now; }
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
__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d);
    return x;
}

template <int W>        // warps per block; a head is split over 8/W blocks
__global__ void __launch_bounds__(32 * W) gdn_prefill_k(
    const bf16* __restrict__ qkv, const bf16* __restrict__ a, const bf16* __restrict__ b, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, float* __restrict__ state, bf16* __restrict__ out, int T, int heads) {
    constexpr int PARTS = 8 / W, NR = C / W;                       // NR: token rows of q and k loaded per warp
    __shared__ __align__(8) bf16 K[C][D], Q[C][D], Kt[D][C], M[C][C], Wq[C][C];
    __shared__ float RK[C], RQ[C], BETA[C], G[C], GC[C], EX[C], EL[C], L[C][C];
    __shared__ float KKp[W][C][C], QKp[W][C][C];

    const int id = blockIdx.x, part = id % PARTS, hid = id / PARTS, seq = hid / heads, h = hid % heads;
    const int t = threadIdx.x, w = t / 32, l = t % 32, g = l >> 2, j = l & 3, v0 = (part * W + w) * 16 + g;
    const size_t row = (size_t)3 * heads * D;
    const bf16* x = qkv + (size_t)seq * T * row + h * D;
    const bf16 *ap = a + (size_t)seq * T * heads + h, *bp = b + (size_t)seq * T * heads + h;
    bf16* o = out + ((size_t)seq * T * heads + h) * D;
    const float rate = expf(A_log[h]), bias = dt_bias[h];

    float s[8][2][4];                                              // the state: krows 16 bl + 8 u + 2j + {0,1}
    #pragma unroll
    for (int bl = 0; bl < 8; ++bl)
        #pragma unroll
        for (int i = 0; i < 8; ++i) s[bl][i >> 2][i & 3] = 0.f;

    uint2 nq[NR], nk[NR];                                          // inputs of the NEXT chunk, loaded one chunk early
    float nv[2][4], na = 0.f, nb = 0.f;
    auto fetch = [&](int c0) {
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int tok = c0 + w + r * W;
            const bool in = tok < T;
            nq[r] = in ? reinterpret_cast<const uint2*>(x + tok * row)[l] : make_uint2(0, 0);
            nk[r] = in ? reinterpret_cast<const uint2*>(x + tok * row + heads * D)[l] : make_uint2(0, 0);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok = c0 + (i >> 2) * 8 + 2 * j + (i & 1);
            nv[i >> 2][i & 3] = tok < T ? float(x[tok * row + 2 * heads * D + v0 + ((i & 2) ? 8 : 0)]) : 0.f;
        }
        if (t < C && c0 + t < T) { na = float(ap[(size_t)(c0 + t) * heads]); nb = float(bp[(size_t)(c0 + t) * heads]); }
    };
    fetch(0);
#ifdef PROF
    unsigned last = clock();
#endif

    for (int c0 = 0; c0 < T; c0 += C) {
        MARK(0)
        __syncthreads();
        MARK(1)
        float val[2][4];
        #pragma unroll
        for (int i = 0; i < 8; ++i) val[i >> 2][i & 3] = nv[i >> 2][i & 3];
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int tok = w + r * W;
            reinterpret_cast<uint2*>(Q[tok])[l] = nq[r];
            reinterpret_cast<uint2*>(K[tok])[l] = nk[r];
            const bf16 *qe = reinterpret_cast<const bf16*>(&nq[r]), *ke = reinterpret_cast<const bf16*>(&nk[r]);
            float qq = 0.f, kk = 0.f;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                Kt[4 * l + e][tok] = ke[e];
                qq += float(qe[e]) * float(qe[e]);
                kk += float(ke[e]) * float(ke[e]);
            }
            qq = warp_sum(qq);
            kk = warp_sum(kk);
            if (l == 0) { RQ[tok] = rsqrtf(qq + 1e-6f) * 0.08838834764831845f; RK[tok] = rsqrtf(kk + 1e-6f); }
        }
        if (t < C) {
            const bool in = c0 + t < T;
            const float at = na + bias;
            G[t] = in ? -rate * (at > 20.f ? at : log1pf(expf(at))) : 0.f;
            BETA[t] = in ? 1.f / (1.f + expf(-nb)) : 0.f;
        }
        MARK(12)
        fetch(c0 + C);
        MARK(2)
        __syncthreads();
        MARK(3)

        if (t == 0) {
            float sum = 0.f;
            #pragma unroll
            for (int i = 0; i < C; ++i) { sum += G[i]; GC[i] = sum; }
        }
        // read the old state with every k and q of the chunk
        float p[2][4] = {}, y[2][4] = {};
        #pragma unroll
        for (int bl = 0; bl < 8; ++bl) {
            const Left sl = left(s[bl]);
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const bf16 *kb = K[8 * u + g] + 16 * bl + 2 * j, *qb = Q[8 * u + g] + 16 * bl + 2 * j;
                mma(p[u], sl, two(kb), two(kb + 8));
                mma(y[u], sl, two(qb), two(qb + 8));
            }
        }
        MARK(10)
        // K K^T and Q K^T, shared out over the warps
        float kkt[2][4] = {}, qkt[2][4] = {};
        #pragma unroll
        for (int i = 0; i < PARTS; ++i) {
            const int e = 16 * (w * PARTS + i) + 2 * j;
            const Left ka = {two(K[g] + e), two(K[g + 8] + e), two(K[g] + e + 8), two(K[g + 8] + e + 8)};
            const Left qa = {two(Q[g] + e), two(Q[g + 8] + e), two(Q[g] + e + 8), two(Q[g + 8] + e + 8)};
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint32_t b0 = two(K[8 * u + g] + e), b1 = two(K[8 * u + g] + e + 8);
                mma(kkt[u], ka, b0, b1);
                mma(qkt[u], qa, b0, b1);
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = g + ((i & 2) ? 8 : 0), c = (i >> 2) * 8 + 2 * j + (i & 1);
            KKp[w][r][c] = kkt[i >> 2][i & 3];
            QKp[w][r][c] = qkt[i >> 2][i & 3];
        }
        MARK(4)
        __syncthreads();
        MARK(5)

        if (t < C) { EX[t] = expf(GC[t]); EL[t] = RK[t] * expf(GC[C - 1] - GC[t]); }
        #pragma unroll
        for (int e = t; e < C * C; e += 32 * W) {
            const int r = e / C, c = e % C;
            float kk = 0.f, qk = 0.f;
            #pragma unroll
            for (int i = 0; i < W; ++i) { kk += KKp[i][r][c]; qk += QKp[i][r][c]; }
            const float f = c <= r ? RK[c] * expf(GC[r] - GC[c]) : 0.f;
            L[r][c] = BETA[r] * RK[r] * f * kk;
            Wq[r][c] = bf16(RQ[r] * f * qk);
        }
        MARK(6)
        __syncthreads();
        MARK(7)

        if (t < C) {                                               // column t of M = (I + L)^-1, stored without the 1
            float m[C];
            #pragma unroll
            for (int i = 0; i < C; ++i) m[i] = i == t ? 1.f : 0.f;
            #pragma unroll
            for (int c = 0; c < C - 1; ++c)
                #pragma unroll
                for (int r = c + 1; r < C; ++r) m[r] -= L[r][c] * m[c];
            #pragma unroll
            for (int i = 0; i < C; ++i) M[i][t] = bf16(i == t ? 0.f : m[i]);
        }
        MARK(13)
        float vn[2][4], up[2][4];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok = (i >> 2) * 8 + 2 * j + (i & 1);
            vn[i >> 2][i & 3] = BETA[tok] * (val[i >> 2][i & 3] - RK[tok] * EX[tok] * p[i >> 2][i & 3]);
            y[i >> 2][i & 3] *= RQ[tok] * EX[tok];
        }
        MARK(8)
        __syncthreads();
        MARK(9)

        const Left rl = left(vn);
        #pragma unroll
        for (int u = 0; u < 2; ++u) mma(vn[u], rl, two(M[8 * u + g] + 2 * j), two(M[8 * u + g] + 2 * j + 8));
        const Left vl = left(vn);
        #pragma unroll
        for (int u = 0; u < 2; ++u) mma(y[u], vl, two(Wq[8 * u + g] + 2 * j), two(Wq[8 * u + g] + 2 * j + 8));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok = (i >> 2) * 8 + 2 * j + (i & 1);
            if (c0 + tok < T) o[(size_t)(c0 + tok) * heads * D + v0 + ((i & 2) ? 8 : 0)] = bf16(y[i >> 2][i & 3]);
            up[i >> 2][i & 3] = vn[i >> 2][i & 3] * EL[tok];
        }
        MARK(11)
        const Left ul = left(up);
        const float cd = EX[C - 1];
        #pragma unroll
        for (int bl = 0; bl < 8; ++bl)
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) s[bl][u][e] *= cd;
                const bf16* kb = Kt[16 * bl + 8 * u + g] + 2 * j;
                mma(s[bl][u], ul, two(kb), two(kb + 8));
            }
    }
    float* so = state + (size_t)hid * D * D + v0;
    #pragma unroll
    for (int bl = 0; bl < 8; ++bl)
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            so[(16 * bl + (i >> 2) * 8 + 2 * j + (i & 1)) * D + ((i & 2) ? 8 : 0)] = s[bl][i >> 2][i & 3];
}

extern "C" int launch(int warps, const bf16* qkv, const bf16* a, const bf16* b, const float* A_log, const float* dt_bias,
                      float* state, bf16* o, int B, int T, int heads, cudaStream_t stream) {
    if (B <= 0 || T <= 0) return 0;
    const int n = B * heads * (8 / warps);
    if (warps == 1) gdn_prefill_k<1><<<n, 32, 0, stream>>>(qkv, a, b, A_log, dt_bias, state, o, T, heads);
    if (warps == 2) gdn_prefill_k<2><<<n, 64, 0, stream>>>(qkv, a, b, A_log, dt_bias, state, o, T, heads);
    if (warps == 4) gdn_prefill_k<4><<<n, 128, 0, stream>>>(qkv, a, b, A_log, dt_bias, state, o, T, heads);
    if (warps == 8) gdn_prefill_k<8><<<n, 256, 0, stream>>>(qkv, a, b, A_log, dt_bias, state, o, T, heads);
    return cudaGetLastError();
}

#ifdef PROF
extern "C" void prof_get(unsigned* h, int clear) {
    if (clear) { unsigned z[16] = {}; cudaMemcpyToSymbol(prof, z, sizeof z); }
    else cudaMemcpyFromSymbol(h, prof, sizeof(unsigned) * 16);
}
#endif
