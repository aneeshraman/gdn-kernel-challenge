// conv1d_prefill in one pass: causal 4-tap convolution per channel, SiLU, and the last 4 inputs (decode's conv_state).
//
// One block computes 4 tokens of one sequence for all 6144 channels, so the 48 KB it writes lie side by side in memory,
// and so do the rows it reads. A thread owns CH neighbouring channels: it loads 7 rows and gets 4 outputs from them,
// instead of loading 4 rows for each output.
#include <cuda_bf16.h>
#include <stdint.h>

constexpr int C = 6144, CH = 16, BLOCK = C / CH;
constexpr int N = CH / 8;                                  // 16-byte words per thread and row (8 bf16 values each)

struct Row { uint32_t w[4 * N]; };                         // 2 channels per 32-bit word, kept as bf16 until used

__device__ __forceinline__ Row load(const uint16_t* p) {
    Row r;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const uint4 u = __ldg((const uint4*)p + i);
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

__global__ void __launch_bounds__(BLOCK) conv1d_prefill_k(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                                                          uint16_t* __restrict__ Y, uint16_t* __restrict__ State, int T) {
    const int t = blockIdx.x * 4, b = blockIdx.y, c0 = threadIdx.x * CH;
    const uint16_t* x = X + (long long)b * T * C + c0;
    uint16_t* y = Y + (long long)b * T * C + c0;

    Row v[7];                                              // tokens t-3 .. t+3; zero outside the sequence
#pragma unroll
    for (int j = 0; j < 7; ++j) {
        const int s = t + j - 3;
        v[j] = s >= 0 && s < T ? load(x + (long long)s * C) : Row{};
    }
    uint2 w[CH];                                           // the 4 weights of each channel
#pragma unroll
    for (int c = 0; c < CH; ++c) w[c] = __ldg((const uint2*)(W + 4 * (c0 + c)));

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
        if (t + r < T)
#pragma unroll
            for (int i = 0; i < N; ++i)
                ((uint4*)(y + (long long)(t + r) * C))[i] = make_uint4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
    }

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

extern "C" int launch(const void* x, const void* w, void* y, void* state, int B, int T, cudaStream_t stream) {
    if (B <= 0 || T <= 0) return 0;
    conv1d_prefill_k<<<dim3((T + 3) / 4, B), BLOCK, 0, stream>>>((const uint16_t*)x, (const uint16_t*)w, (uint16_t*)y,
                                                                 (uint16_t*)state, T);
    return cudaGetLastError();
}
