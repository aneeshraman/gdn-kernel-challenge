// conv1d_prefill for the full model: the input comes straight from an 8-bit multiply (mul8.cu), x = X * scale[token] * R[channel].
#include <cuda_bf16.h>
#include <stdint.h>

using H = __nv_bfloat16;
using H2 = __nv_bfloat162;

constexpr int C = 6144;
constexpr int BLOCK = 256;
constexpr int C_BLOCKS = C / (2 * BLOCK);  // 12 blocks across 6144 channels

__global__ void __launch_bounds__(BLOCK) conv1d_prefill_bf16_k(
    const int* __restrict__ X, const float* __restrict__ scale, const float* __restrict__ R,
    const H* __restrict__ W,
    H* __restrict__ Y,
    H* __restrict__ S,
    const H* __restrict__ P,                                       // the last 4 tokens of the previous piece, or null
    int T, int stride, int B
) {
    const int tile_t = (int)blockIdx.x / C_BLOCKS;
    const int blk_c = (int)blockIdx.x - tile_t * C_BLOCKS;
    const int t0 = tile_t * 4;
    const int c0 = (blk_c * BLOCK + (int)threadIdx.x) * 2;
    const int b = (int)blockIdx.y;

    const int* x = X + (long long)b * stride + c0;
    const float2 rc = *reinterpret_cast<const float2*>(R + c0);
    H* y = Y + (long long)b * C + c0;

    float2 v[7];
    #pragma unroll
    for (int j = 0; j < 7; ++j) {
        const int tt = t0 + j - 3;
        v[j] = make_float2(0.f, 0.f);
        if (tt >= 0 && tt < T) {
            const long long row = (long long)tt * B;
            const int2 i = *reinterpret_cast<const int2*>(x + row * stride);
            const float s = scale[row + b];
            v[j] = make_float2(i.x * (s * rc.x), i.y * (s * rc.y));
        }
        if (P && tt < 0) {
            const H* p = P + (long long)b * C * 4 + (long long)c0 * 4 + 4 + tt;
            v[j] = make_float2(float(p[0]), float(p[4]));
        }
    }

    const H2* wp = reinterpret_cast<const H2*>(W + 4 * c0);
    const float2 w0a = __bfloat1622float2(__ldg(wp + 0));
    const float2 w0b = __bfloat1622float2(__ldg(wp + 1));
    const float2 w1a = __bfloat1622float2(__ldg(wp + 2));
    const float2 w1b = __bfloat1622float2(__ldg(wp + 3));

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float a0 = v[r].x * w0a.x + v[r + 1].x * w0a.y + v[r + 2].x * w0b.x + v[r + 3].x * w0b.y;
        const float a1 = v[r].y * w1a.x + v[r + 1].y * w1a.y + v[r + 2].y * w1b.x + v[r + 3].y * w1b.y;
        if (t0 + r < T) {
            *reinterpret_cast<H2*>(y + (long long)(t0 + r) * B * C) =
                __floats2bfloat162_rn(a0 / (1.f + __expf(-a0)), a1 / (1.f + __expf(-a1)));
        }
    }

    // Write conv_state [B, C, 4] directly on the tail wave to avoid a separate PyTorch transpose/pad kernel.
    if (t0 + 4 > T - 4) {
        H* s = S + (long long)b * C * 4 + (long long)c0 * 4;
        if (t0 == 0 && T < 4) {
            const H z = __float2bfloat16(0.f);
            for (int j = 0; j < 4 - T; ++j) {
                s[j] = z;
                s[4 + j] = z;
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int tt = t0 + r;
            if (tt >= T - 4 && tt < T) {
                const int j = tt - (T - 4);
                s[j] = H(v[r + 3].x);
                s[4 + j] = H(v[r + 3].y);
            }
        }
    }
}

extern "C" int launch(const void* x, const void* scale, const void* r, const void* w, void* y, void* s, const void* p, int B, int T, int stride, cudaStream_t stream) {
    if (B <= 0 || T <= 0) return 0;
    const int n_t_tiles = (T + 3) / 4;
    conv1d_prefill_bf16_k<<<dim3(n_t_tiles * C_BLOCKS, B), BLOCK, 0, stream>>>(
        static_cast<const int*>(x), static_cast<const float*>(scale), static_cast<const float*>(r),
        static_cast<const H*>(w),
        static_cast<H*>(y),
        static_cast<H*>(s),
        static_cast<const H*>(p),
        T, stride, B
    );
    return cudaGetLastError();
}
