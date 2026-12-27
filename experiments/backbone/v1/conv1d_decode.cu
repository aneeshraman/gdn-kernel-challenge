// conv1d_decode: shift each channel's 4-token window by one, append x, y = silu(window . weight). bf16, fp32 math.
// The window of a channel is 4 x 16 bits = one 64-bit word, so "shift and append" is just two 32-bit shifts.
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ float lo(uint32_t v) { return __uint_as_float(v << 16); }          // bf16 = top half of an fp32
__device__ __forceinline__ float hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

constexpr int THREADS = 128;

__global__ void __launch_bounds__(THREADS) conv1d_decode_k(const uint32_t* __restrict__ x, uint4* __restrict__ state,
                                                           const uint4* __restrict__ w, __nv_bfloat162* __restrict__ y, int pairs, int stride) {
    const size_t i = (size_t)blockIdx.x * THREADS + threadIdx.x;   // each thread handles two neighbouring channels
    const uint32_t xx = x[i / pairs * (stride / 2) + i % pairs];
    const uint4 s = state[i], k = w[i % pairs];
    const uint4 n = {s.x >> 16 | s.y << 16, s.y >> 16 | xx << 16, s.z >> 16 | s.w << 16, s.w >> 16 | (xx & 0xffff0000u)};
    state[i] = n;
    const float a = lo(n.x) * lo(k.x) + hi(n.x) * hi(k.x) + lo(n.y) * lo(k.y) + hi(n.y) * hi(k.y);
    const float b = lo(n.z) * lo(k.z) + hi(n.z) * hi(k.z) + lo(n.w) * lo(k.w) + hi(n.w) * hi(k.w);
    y[i] = __floats2bfloat162_rn(a / (1.f + __expf(-a)), b / (1.f + __expf(-b)));
}

extern "C" int conv1d_decode_launch(const void* x, void* state, const void* w, void* y, int B, int C, int stride, cudaStream_t s) {
    if (B <= 0) return 0;
    conv1d_decode_k<<<(size_t)B * C / (2 * THREADS), THREADS, 0, s>>>((const uint32_t*)x, (uint4*)state, (const uint4*)w, (__nv_bfloat162*)y, C / 2, stride);
    return cudaGetLastError();
}
