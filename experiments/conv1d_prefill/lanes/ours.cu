// conv1d_prefill in whole-row blocks: how a thread's channels are spread, how many it owns, and how tall a block is.
//   S     outputs (tokens) per thread          N   16-byte pieces per thread and row (8 channels each)
//   TILES groups of S tokens in one block (the block is S * TILES * 12 KB of side-by-side memory)
//   LANES false: a thread's pieces are neighbours (every load covers half of each 32-byte memory sector when N = 2)
//         true:  neighbouring threads take neighbouring pieces, so each load or store of 32 threads is 512 bytes in a row
//   LATE  all outputs are computed first and stored together at the end
#include <cuda_bf16.h>
#include <stdint.h>
constexpr int C = 6144;

__device__ __forceinline__ float lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ float silu(float a) {
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(a * -1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
    return a * r;
}
__device__ __forceinline__ uint32_t pack(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *(const uint32_t*)&h;
}
union Piece { uint4 v; uint32_t w[4]; };

template <int S, int N, int TILES, bool LANES, bool LATE>
__global__ void __launch_bounds__(C / (8 * N) * TILES) conv_k(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                                                             uint16_t* __restrict__ Y, uint16_t* __restrict__ State, int T) {
    constexpr int PER = C / (8 * N);                       // threads for one group of S tokens
    const int tile = threadIdx.x / PER, id = threadIdx.x - tile * PER;
    const int t = (blockIdx.x * TILES + tile) * S, b = blockIdx.y;
    if (t >= T) return;
    int c0[N];                                             // first channel of each piece
#pragma unroll
    for (int i = 0; i < N; ++i) c0[i] = LANES ? (id / 32 * N + i) * 256 + id % 32 * 8 : (id * N + i) * 8;
    const uint16_t* x = X + (long long)b * T * C;
    uint16_t* y = Y + (long long)b * T * C;
    uint4 v[S + 3][N];
#pragma unroll
    for (int j = 0; j < S + 3; ++j)
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const int s = t + j - 3;
            v[j][i] = s >= 0 && s < T ? __ldg((const uint4*)(x + (long long)s * C + c0[i])) : make_uint4(0, 0, 0, 0);
        }
    uint4 w[N][4];                                         // 2 channels' weights per piece of 16 bytes
#pragma unroll
    for (int i = 0; i < N; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) w[i][k] = __ldg((const uint4*)(W + 4 * c0[i]) + k);
    uint4 o[S][N];
#pragma unroll
    for (int r = 0; r < S; ++r)
#pragma unroll
        for (int i = 0; i < N; ++i) {
            auto two = [&](uint32_t a, uint32_t e, uint32_t f, uint32_t g, const uint4& q) {
                return pack(silu(lo(a) * lo(q.x) + lo(e) * hi(q.x) + lo(f) * lo(q.y) + lo(g) * hi(q.y)),
                            silu(hi(a) * lo(q.z) + hi(e) * hi(q.z) + hi(f) * lo(q.w) + hi(g) * hi(q.w)));
            };
            const uint4 &a = v[r][i], &e = v[r + 1][i], &f = v[r + 2][i], &g = v[r + 3][i];
            o[r][i] = make_uint4(two(a.x, e.x, f.x, g.x, w[i][0]), two(a.y, e.y, f.y, g.y, w[i][1]),
                                 two(a.z, e.z, f.z, g.z, w[i][2]), two(a.w, e.w, f.w, g.w, w[i][3]));
            if (!LATE && t + r < T) *(uint4*)(y + (long long)(t + r) * C + c0[i]) = o[r][i];
        }
    if (LATE)
#pragma unroll
        for (int r = 0; r < S; ++r)
            if (t + r < T)
#pragma unroll
                for (int i = 0; i < N; ++i) *(uint4*)(y + (long long)(t + r) * C + c0[i]) = o[r][i];
    if (t + S <= T - 4) return;
#pragma unroll
    for (int i = 0; i < N; ++i) {                          // conv_state [B, C, 4]
        uint16_t* s = State + ((long long)b * C + c0[i]) * 4;
        if (t + S == T && T >= 4) {
            const uint4 &a = v[S - 1][i], &e = v[S][i], &f = v[S + 1][i], &g = v[S + 2][i];
            auto four = [](uint32_t a, uint32_t e, uint32_t f, uint32_t g) {
                return make_uint4((a & 0xffff) | (e << 16), (f & 0xffff) | (g << 16), (a >> 16) | (e & 0xffff0000u), (f >> 16) | (g & 0xffff0000u));
            };
            ((uint4*)s)[0] = four(a.x, e.x, f.x, g.x);
            ((uint4*)s)[1] = four(a.y, e.y, f.y, g.y);
            ((uint4*)s)[2] = four(a.z, e.z, f.z, g.z);
            ((uint4*)s)[3] = four(a.w, e.w, f.w, g.w);
        } else {
            for (int r = 0; r < S; ++r) {
                Piece p;
                p.v = v[3 + r][i];
                for (int c = 0; c < 8; ++c) {
                    if (r == 0 && t == 0) for (int j = 0; j < 4 - T; ++j) s[4 * c + j] = 0;
                    if (t + r >= T - 4 && t + r < T) s[4 * c + t + r - (T - 4)] = (uint16_t)(p.w[c / 2] >> (16 * (c & 1)));
                }
            }
        }
    }
}

extern "C" int launch(int S, int N, int TILES, int LANES, int LATE, const void* x, const void* w, void* y, void* s, int B, int T, cudaStream_t stream) {
#define V(s_, n_, k_, l_, e_) if (S == s_ && N == n_ && TILES == k_ && LANES == l_ && LATE == e_) { \
    conv_k<s_, n_, k_, l_, e_><<<dim3((T + s_ * k_ - 1) / (s_ * k_), B), C / (8 * n_) * k_, 0, stream>>>( \
        (const uint16_t*)x, (const uint16_t*)w, (uint16_t*)y, (uint16_t*)s, T); \
    return cudaGetLastError(); }
    VARIANT_LIST
#undef V
    return -1;
}
