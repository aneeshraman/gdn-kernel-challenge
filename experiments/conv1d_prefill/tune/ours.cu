// conv1d_prefill: every idea tried after the first submitted version, in one template, plus copy-only speed limits.
//   S     outputs (tokens) per thread and step          CH   channels per thread          BLOCK  threads per block
//         (CH * BLOCK = 6144 means that one block covers whole rows: S * 12 KB side by side in memory)
//   SEG   steps one thread walks before it ends (its last 3 rows stay in registers, so they are not read twice)
//   PIECE rows fetched into the L2 together before they are computed (0 = off)
//   HINT  0 none, 1 inputs marked "evict first" in the L2, 2 only on their last use, 3 fetch 256 bytes per miss
//   FAST  approximate exp and reciprocal (about 22 good bits, the output keeps 8)
// solution.py lists the versions to compile (VARIANT_LIST, LIMIT_LIST).
#include <cuda_bf16.h>
#include <stdint.h>
constexpr int C = 6144;

template <int N> struct Raw { uint32_t w[N]; };           // 2 bf16 values per word

template <int N, int HINT> __device__ __forceinline__ Raw<N> load(const uint16_t* p, uint64_t pol) {
    Raw<N> r;
    if constexpr (N == 8) {
        const Raw<4> a = load<4, HINT>(p, pol), b = load<4, HINT>(p + 8, pol);
        for (int i = 0; i < 4; ++i) r.w[i] = a.w[i], r.w[4 + i] = b.w[i];
    } else if constexpr (HINT == 1) {
        if constexpr (N == 1) asm("ld.global.nc.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(r.w[0]) : "l"(p), "l"(pol));
        if constexpr (N == 2) asm("ld.global.nc.L2::cache_hint.v2.b32 {%0,%1}, [%2], %3;" : "=r"(r.w[0]), "=r"(r.w[1]) : "l"(p), "l"(pol));
        if constexpr (N == 4) asm("ld.global.nc.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(r.w[0]), "=r"(r.w[1]), "=r"(r.w[2]), "=r"(r.w[3]) : "l"(p), "l"(pol));
    } else if constexpr (HINT == 3) {
        if constexpr (N == 1) asm("ld.global.nc.L2::256B.b32 %0, [%1];" : "=r"(r.w[0]) : "l"(p));
        if constexpr (N == 2) asm("ld.global.nc.L2::256B.v2.b32 {%0,%1}, [%2];" : "=r"(r.w[0]), "=r"(r.w[1]) : "l"(p));
        if constexpr (N == 4) asm("ld.global.nc.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(r.w[0]), "=r"(r.w[1]), "=r"(r.w[2]), "=r"(r.w[3]) : "l"(p));
    } else {
        if constexpr (N == 1) r.w[0] = __ldg((const uint32_t*)p);
        if constexpr (N == 2) { uint2 u = __ldg((const uint2*)p); r.w[0] = u.x; r.w[1] = u.y; }
        if constexpr (N == 4) { uint4 u = __ldg((const uint4*)p); r.w[0] = u.x; r.w[1] = u.y; r.w[2] = u.z; r.w[3] = u.w; }
    }
    return r;
}
template <int N> __device__ __forceinline__ void store(uint16_t* p, const Raw<N>& r) {
    if constexpr (N == 1) *(uint32_t*)p = r.w[0];
    if constexpr (N == 2) *(uint2*)p = make_uint2(r.w[0], r.w[1]);
    if constexpr (N >= 4) *(uint4*)p = make_uint4(r.w[0], r.w[1], r.w[2], r.w[3]);
    if constexpr (N == 8) ((uint4*)p)[1] = make_uint4(r.w[4], r.w[5], r.w[6], r.w[7]);
}
__device__ __forceinline__ float lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
template <bool FAST> __device__ __forceinline__ float silu(float a) {
    if constexpr (FAST) {
        float e, r;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(a * -1.4426950408889634f));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
        return a * r;
    } else return a / (1.f + __expf(-a));
}
__device__ __forceinline__ uint64_t evict_first() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 0f3F800000;" : "=l"(p));
    return p;
}

template <int S, int CH, int BLOCK, int SEG, int PIECE, int HINT, bool FAST>
__global__ void __launch_bounds__(BLOCK) conv_k(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                                                uint16_t* __restrict__ Y, uint16_t* __restrict__ St, int T) {
    constexpr int N = CH / 2, CB = C / (CH * BLOCK), NOW = HINT == 2 ? 1 : HINT, LATER = HINT == 2 ? 0 : HINT;
    int id = blockIdx.x, b = blockIdx.y;
    if constexpr (PIECE > 0) {               // first the blocks that fetch a piece, then the ones that compute it
        constexpr int FETCH = PIECE * (C / 64) / (BLOCK * 4), WORK = PIECE / S * CB;
        const int piece = id / (FETCH + WORK), r = id - piece * (FETCH + WORK);
        if (r < FETCH) {
            const char* p = (const char*)(X + (long long)piece * PIECE * C) + ((long long)r * BLOCK + threadIdx.x) * 512;
#pragma unroll
            for (int i = 0; i < 4; ++i) asm volatile("prefetch.global.L2 [%0];" :: "l"(p + i * 128));
            return;
        }
        id = piece * WORK + r - FETCH;
        b = id / (T / S * CB);
        id -= b * (T / S * CB);
    }
    const int g = id / CB, c0 = ((id - g * CB) * BLOCK + threadIdx.x) * CH, t0 = g * S * SEG;
    const uint16_t* x = X + (long long)b * T * C + c0;
    uint16_t* y = Y + (long long)b * T * C + c0;
    const uint64_t pol = HINT == 1 || HINT == 2 ? evict_first() : 0;
    const Raw<N> zero = {};
    Raw<N> v[S + 3];
#pragma unroll
    for (int j = 0; j < 3; ++j) v[j] = t0 + j - 3 >= 0 ? load<N, NOW>(x + (long long)(t0 + j - 3) * C, pol) : zero;
    uint2 w[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) w[c] = __ldg((const uint2*)(W + 4 * (c0 + c)));
    for (int seg = 0; seg < SEG; ++seg) {
        const int t = t0 + seg * S;
        if (SEG > 1 && t >= T) break;
#pragma unroll
        for (int j = 0; j < S; ++j)          // the last 3 rows are read once more, by the next thread down
            v[3 + j] = t + j < T ? (j < S - 3 ? load<N, NOW>(x + (long long)(t + j) * C, pol)
                                              : load<N, LATER>(x + (long long)(t + j) * C, pol)) : zero;
#pragma unroll
        for (int r = 0; r < S; ++r) {
            Raw<N> o;
#pragma unroll
            for (int n = 0; n < N; ++n) {
                const uint2 a = w[2 * n], d = w[2 * n + 1];
                const float p = lo(v[r].w[n]) * lo(a.x) + lo(v[r + 1].w[n]) * hi(a.x) + lo(v[r + 2].w[n]) * lo(a.y) + lo(v[r + 3].w[n]) * hi(a.y);
                const float q = hi(v[r].w[n]) * lo(d.x) + hi(v[r + 1].w[n]) * hi(d.x) + hi(v[r + 2].w[n]) * lo(d.y) + hi(v[r + 3].w[n]) * hi(d.y);
                const __nv_bfloat162 h = __floats2bfloat162_rn(silu<FAST>(p), silu<FAST>(q));
                o.w[n] = *(const uint32_t*)&h;
            }
            if (t + r < T) store<N>(y + (long long)(t + r) * C, o);
        }
        if (t + S > T - 4) {                 // conv_state [B, C, 4]: the last 4 inputs of every channel
            uint16_t* s = St + ((long long)b * C + c0) * 4;
            if (T >= 4 && t + S == T) {      // all 4 are here: one 8-byte word per channel
#pragma unroll
                for (int n = 0; n < N; ++n) {
                    const uint32_t a = v[S - 1].w[n], e = v[S].w[n], f = v[S + 1].w[n], h = v[S + 2].w[n];
                    ((uint4*)s)[n] = make_uint4((a & 0xffff) | (e << 16), (f & 0xffff) | (h << 16),
                                                (a >> 16) | (e & 0xffff0000u), (f >> 16) | (h & 0xffff0000u));
                }
            } else {
                for (int c = 0; c < CH; ++c) {
                    for (int j = 0; t == 0 && j < 4 - T; ++j) s[4 * c + j] = 0;
                    for (int r = 0; r < S; ++r)
                        if (t + r >= T - 4 && t + r < T) s[4 * c + t + r - (T - 4)] = (uint16_t)(v[3 + r].w[c / 2] >> (16 * (c & 1)));
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) v[j] = v[S + j];
    }
}

// Speed limits (not real kernels): MODE 0 copies x to y, 1 only reads x, 2 only writes y.
template <int S, int CH, int BLOCK, int HINT, int MODE>
__global__ void __launch_bounds__(BLOCK) move_k(const uint16_t* __restrict__ X, uint16_t* __restrict__ Y, int T) {
    constexpr int N = CH / 2, CB = C / (CH * BLOCK);
    const int g = blockIdx.x / CB, c0 = ((blockIdx.x - g * CB) * BLOCK + threadIdx.x) * CH;
    const long long at = ((long long)blockIdx.y * T + g * S) * C + c0;
    const uint64_t pol = HINT == 1 ? evict_first() : 0;
    Raw<N> v[S];
#pragma unroll
    for (int j = 0; j < S; ++j)
        if constexpr (MODE != 2) v[j] = load<N, HINT>(X + at + (long long)j * C, pol);
        else for (int n = 0; n < N; ++n) v[j].w[n] = c0 + j;
    if constexpr (MODE == 1) {
        uint32_t h = 0;
#pragma unroll
        for (int j = 0; j < S; ++j) for (int n = 0; n < N; ++n) h ^= v[j].w[n] * (2 * j + 1);
        if (h == 0x9e3779b9u && T < 0) Y[at] = h;
        asm volatile("" :: "r"(h));
    } else {
#pragma unroll
        for (int j = 0; j < S; ++j) store<N>(Y + at + (long long)j * C, v[j]);
    }
}

extern "C" int launch(int S, int CH, int BLOCK, int SEG, int PIECE, int HINT, int FAST, const void* x, const void* w, void* y,
                      void* s, int B, int T, cudaStream_t stream) {
    const int cb = C / (CH * BLOCK), rows = S * SEG;
    const dim3 grid = PIECE ? dim3(B * T / PIECE * (PIECE * (C / 64) / (BLOCK * 4) + PIECE / S * cb), 1) : dim3((T + rows - 1) / rows * cb, B);
    if (PIECE && (T % S || B * T % PIECE || PIECE * (C / 64) % (BLOCK * 4))) return -2;
#define V(s_, c_, k_, g_, p_, h_, f_) \
    if (S == s_ && CH == c_ && BLOCK == k_ && SEG == g_ && PIECE == p_ && HINT == h_ && FAST == f_) { \
        conv_k<s_, c_, k_, g_, p_, h_, f_><<<grid, BLOCK, 0, stream>>>((const uint16_t*)x, (const uint16_t*)w, (uint16_t*)y, \
                                                                      (uint16_t*)s, T); \
        return cudaGetLastError(); }
    VARIANT_LIST
#undef V
    return -1;
}
extern "C" int limit(int S, int CH, int BLOCK, int HINT, int MODE, const void* x, void* y, int B, int T, cudaStream_t stream) {
    if (MODE == 3) return cudaMemcpyAsync(y, x, (size_t)B * T * C * 2, cudaMemcpyDeviceToDevice, stream);
#define V(s_, c_, k_, h_, m_) if (S == s_ && CH == c_ && BLOCK == k_ && HINT == h_ && MODE == m_) { \
    const dim3 grid(T / S * (C / (CH * BLOCK)), B); \
    move_k<s_, c_, k_, h_, m_><<<grid, BLOCK, 0, stream>>>((const uint16_t*)x, (uint16_t*)y, T); return cudaGetLastError(); }
    LIMIT_LIST
#undef V
    return -1;
}
