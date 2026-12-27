// conv1d_decode: shift each channel's 4-token window by one, append x, y = silu(window . weight). bf16, fp32 math.
// The window of a channel is 4 x 16 bits = one 64-bit word, so "shift and append" is a single funnel shift per half.
#include <cuda_bf16.h>
#include <stdint.h>
using bf16 = __nv_bfloat16;

__device__ __forceinline__ float lo(uint32_t v) { return __uint_as_float(v << 16); }          // bf16 = top half of an fp32
__device__ __forceinline__ float hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

template <int N, int THREADS>                                      // channels per thread (2, 4, 8) and threads per block
__global__ void __launch_bounds__(THREADS) conv_decode_k(const bf16* __restrict__ x, uint4* __restrict__ state,
                                                         const uint4* __restrict__ w, bf16* __restrict__ y, int C) {
    const size_t i0 = ((size_t)blockIdx.x * THREADS + threadIdx.x) * N;
    const int c0 = (int)(i0 % C);
    union Vec { uint2 u2; uint4 u4; uint32_t w[4]; __device__ Vec() {} } in, out;
    uint4 s[N / 2], k[N / 2];
    if (N == 2) in.w[0] = *reinterpret_cast<const uint32_t*>(x + i0);
    if (N == 4) in.u2 = *reinterpret_cast<const uint2*>(x + i0);
    if (N == 8) in.u4 = *reinterpret_cast<const uint4*>(x + i0);
    #pragma unroll
    for (int i = 0; i < N / 2; ++i) { s[i] = state[i0 / 2 + i]; k[i] = w[c0 / 2 + i]; }
    #pragma unroll
    for (int i = 0; i < N / 2; ++i) {
        const uint32_t xx = in.w[i];
        const uint4 n = {s[i].x >> 16 | s[i].y << 16, s[i].y >> 16 | xx << 16,
                         s[i].z >> 16 | s[i].w << 16, s[i].w >> 16 | (xx & 0xffff0000u)};
        state[i0 / 2 + i] = n;
        const float a = lo(n.x) * lo(k[i].x) + hi(n.x) * hi(k[i].x) + lo(n.y) * lo(k[i].y) + hi(n.y) * hi(k[i].y);
        const float b = lo(n.z) * lo(k[i].z) + hi(n.z) * hi(k[i].z) + lo(n.w) * lo(k[i].w) + hi(n.w) * hi(k[i].w);
        const __nv_bfloat162 r = __floats2bfloat162_rn(a / (1.f + __expf(-a)), b / (1.f + __expf(-b)));
        out.w[i] = *reinterpret_cast<const uint32_t*>(&r);
    }
    if (N == 2) *reinterpret_cast<uint32_t*>(y + i0) = out.w[0];
    if (N == 4) *reinterpret_cast<uint2*>(y + i0) = out.u2;
    if (N == 8) *reinterpret_cast<uint4*>(y + i0) = out.u4;
}
__global__ void noop_k() {}

template <int N, int THREADS>
void go(const void* x, void* s, const void* w, void* y, int B, int C, cudaStream_t st) {
    conv_decode_k<N, THREADS><<<(size_t)B * C / (N * THREADS), THREADS, 0, st>>>((const bf16*)x, (uint4*)s, (const uint4*)w, (bf16*)y, C);
}
extern "C" int launch(int v, const void* x, void* s, const void* w, void* y, int B, int C, cudaStream_t st) {
    if (B <= 0) return 0;
    if (v == 0) go<2, 128>(x, s, w, y, B, C, st);
    if (v == 1) go<2, 256>(x, s, w, y, B, C, st);
    if (v == 2) go<4, 64>(x, s, w, y, B, C, st);
    if (v == 3) go<4, 128>(x, s, w, y, B, C, st);
    if (v == 4) go<4, 256>(x, s, w, y, B, C, st);
    if (v == 5) go<8, 32>(x, s, w, y, B, C, st);
    if (v == 6) go<8, 64>(x, s, w, y, B, C, st);
    if (v == 7) go<8, 128>(x, s, w, y, B, C, st);
    if (v == 8) go<8, 256>(x, s, w, y, B, C, st);
    if (v == 9) noop_k<<<1, 32, 0, st>>>();
    return cudaGetLastError();
}
