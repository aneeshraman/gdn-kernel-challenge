// The whole-row conv1d_prefill (../rows) with its loads and stores in different orders.
//   N      16-byte pieces per thread and row (8 channels each)
//   ROWS   0 oldest row first, 1 the 4 new rows first, 2 newest first
//   WHEN   weights loaded 0 after the rows, 1 before them
//   WIDE   weights in 0 8-byte, 1 16-byte loads
//   STORE  0 each output row as soon as it is ready, 1 all together at the end
//   L1     0 normal loads, 1 without keeping the inputs in the L1 cache
#include <cuda_bf16.h>
#include <stdint.h>

constexpr int C = 6144;

template <int N> struct Row { uint32_t w[4 * N]; };                         // 2 channels per 32-bit word, kept as bf16 until used

template <int N, int L1> __device__ __forceinline__ Row<N> load(const uint16_t* p) {
    Row<N> r;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        uint4 u;
        if constexpr (L1) asm("ld.global.nc.L1::no_allocate.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"((const uint4*)p + i));
        else u = __ldg((const uint4*)p + i);
        r.w[4 * i] = u.x, r.w[4 * i + 1] = u.y, r.w[4 * i + 2] = u.z, r.w[4 * i + 3] = u.w;
    }
    return r;
}
__device__ __forceinline__ float lo(uint32_t w) { return __uint_as_float(w << 16); }          // bf16 is the top half
__device__ __forceinline__ float hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }  // of a 32-bit float

// a / (1 + e^-a) with the GPU's fast exp and reciprocal: about 22 correct bits, and the output keeps only 8
__device__ __forceinline__ float silu(float a) {
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(a * -1.4426950408889634f));              // e^-a = 2^(-a log2 e)
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
    return a * r;
}

template <int N, int ROWS, int WHEN, int WIDE, int STORE, int L1>
__global__ void __launch_bounds__(C / (8 * N)) conv1d_prefill_k(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                                                          uint16_t* __restrict__ Y, uint16_t* __restrict__ State, int T) {
    constexpr int CH = 8 * N;
    const int t = blockIdx.x * 4, b = blockIdx.y, c0 = threadIdx.x * CH;
    const uint16_t* x = X + (long long)b * T * C + c0;
    uint16_t* y = Y + (long long)b * T * C + c0;

    Row<N> v[7];
    uint2 w[CH];
    auto weights = [&]() {
        if constexpr (WIDE) {
#pragma unroll
            for (int c = 0; c < CH; c += 2) { const uint4 u = __ldg((const uint4*)(W + 4 * (c0 + c))); w[c] = make_uint2(u.x, u.y); w[c + 1] = make_uint2(u.z, u.w); }
        } else {
#pragma unroll
            for (int c = 0; c < CH; ++c) w[c] = __ldg((const uint2*)(W + 4 * (c0 + c)));
        }
    };
    if (WHEN == 1) weights();
#pragma unroll
    for (int i = 0; i < 7; ++i) {
        const int j = ROWS == 0 ? i : ROWS == 1 ? (i + 3) % 7 : 6 - i, s = t + j - 3;
        v[j] = s >= 0 && s < T ? load<N, L1>(x + (long long)s * C) : Row<N>{};
    }
    if (WHEN == 0) weights();
    uint4 late[4][N];

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t o[4 * N];
#pragma unroll
        for (int n = 0; n < 4 * N; ++n) {
            const uint2 p = w[2 * n], q = w[2 * n + 1];
            const uint32_t a = v[r].w[n], b1 = v[r + 1].w[n], c = v[r + 2].w[n], d = v[r + 3].w[n];
            const __nv_bfloat162 h = __floats2bfloat162_rn(silu(lo(a) * lo(p.x) + lo(b1) * hi(p.x) + lo(c) * lo(p.y) + lo(d) * hi(p.y)),
                                                           silu(hi(a) * lo(q.x) + hi(b1) * hi(q.x) + hi(c) * lo(q.y) + hi(d) * hi(q.y)));
            o[n] = *(const uint32_t*)&h;
        }
#pragma unroll
        for (int i = 0; i < N; ++i) {
            late[r][i] = make_uint4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
            if (!STORE && t + r < T) ((uint4*)(y + (long long)(t + r) * C))[i] = late[r][i];
        }
    }
    if (STORE)
#pragma unroll
        for (int r = 0; r < 4; ++r)
            if (t + r < T)
#pragma unroll
                for (int i = 0; i < N; ++i) ((uint4*)(y + (long long)(t + r) * C))[i] = late[r][i];

    if (t + 4 <= T - 4) return;                            // only the end of a sequence writes conv_state [B, C, 4]
    uint16_t* s = State + ((long long)b * C + c0) * 4;
    if (t + 4 == T) {                                      // its 4 tokens are the state: one 8-byte word per channel
#pragma unroll
        for (int n = 0; n < 4 * N; ++n) {
            const uint32_t a = v[3].w[n], b1 = v[4].w[n], c = v[5].w[n], d = v[6].w[n];
            ((uint4*)s)[n] = make_uint4((a & 0xffff) | (b1 << 16), (c & 0xffff) | (d << 16),
                                        (a >> 16) | (b1 & 0xffff0000u), (c >> 16) | (d & 0xffff0000u));
        }
        return;
    }
    for (int c = 0; c < CH; ++c) {                         // T is not a multiple of 4: value by value
        for (int j = 0; t == 0 && j < 4 - T; ++j) s[4 * c + j] = 0;
        for (int r = 0; r < 4; ++r)
            if (t + r >= T - 4 && t + r < T) s[4 * c + t + r - (T - 4)] = (uint16_t)(v[3 + r].w[c / 2] >> (16 * (c & 1)));
    }
}

extern "C" int launch(int N, int ROWS, int WHEN, int WIDE, int STORE, int L1, const void* x, const void* w, void* y, void* state, int B, int T,
                      cudaStream_t stream) {
#define V(n_, r_, k_, d_, s_, l_) if (N == n_ && ROWS == r_ && WHEN == k_ && WIDE == d_ && STORE == s_ && L1 == l_) { \
    conv1d_prefill_k<n_, r_, k_, d_, s_, l_><<<dim3((T + 3) / 4, B), C / (8 * n_), 0, stream>>>( \
        (const uint16_t*)x, (const uint16_t*)w, (uint16_t*)y, (uint16_t*)state, T); \
    return cudaGetLastError(); }
    VARIANT_LIST
#undef V
    return -1;
}
