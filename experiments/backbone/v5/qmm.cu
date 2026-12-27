// Multiply by a weight matrix stored in 8 bits:  Y[b, o] = sum_i W[o, i] X[b, i],  for 1 to 64 rows b (decode steps).
//
// A decode step touches every weight once, so its speed is set by how many bytes the weights take. They are stored as
// 8-bit integers with one scale per 32 inputs, in 16 x 32 tiles laid out so that each lane's 16 bytes are exactly the two
// Tensor Core operands it needs. A warp owns 16 outputs; the integers are exact in bf16, and each group's scale is applied
// to the group's partial sum.
//
// What surrounds the multiply is done in the same kernel, without extra launches or trips to memory:
//   in   RMSNorm of X: the per-input weights go into X as it is staged, the 1/rms factor multiplies the result
// The projections back to the residual stream have few outputs and many inputs, so they are also split over the inputs: each
// block leaves its partial sums in memory, and whichever block of a group finishes last adds them up. The number of warps
// and splits is chosen so that the blocks just fill the GPU's processors.
//   out  plain | SwiGLU (rows g, g+8 of a tile are the gate and "up" value of one output) | add to the residual | fp16 logits
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
using bf16 = __nv_bfloat16;
constexpr int MAX_WARPS = 10;
enum { PLAIN, SWIGLU, RESIDUAL, LOGITS };

__device__ __forceinline__ uint32_t pack(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// NB: groups of 8 rows; KC: inputs staged at a time
template <int NB, int KC, int OUT>
__global__ void __launch_bounds__(32 * MAX_WARPS) qmm_k(const uint4* __restrict__ W, const uint32_t* __restrict__ scales, const bf16* __restrict__ X,
                                                 int x_stride, const float* __restrict__ w1, void* __restrict__ Y, int y_stride,
                                                 int B, int I, int rows, float eps,
                                                 int splits, float4* partial, int* __restrict__ done) {
    constexpr int ROWS = 8 * NB, SEGS = KC / 256, KS = KC + 8;      // the padding spreads rows over shared-memory banks
    __shared__ __align__(16) bf16 xs[ROWS][KS];
    __shared__ float part[ROWS][16];
    const int w = threadIdx.x / 32, l = threadIdx.x % 32, g = l >> 2, j = l & 3, WP = blockDim.x / 32;
    const int group = blockIdx.x / splits, split = blockIdx.x % splits, r = group * WP + w;
    float acc[NB][4] = {};
    const uint4* wp = W + (size_t)r * (I / 32) * 32 + l;
    const uint32_t* sp = scales + (size_t)r * (I / 32) * 8 + g;
    const int begin = I / splits * split, end = begin + I / splits;
    for (int k0 = begin; k0 < end; k0 += KC) {
        uint4 q[KC / 32];
        uint32_t sc[KC / 32];
        if (r < rows)
            #pragma unroll
            for (int c = 0; c < KC / 32; ++c) { q[c] = wp[(size_t)(k0 / 32 + c) * 32]; sc[c] = sp[(size_t)(k0 / 32 + c) * 8]; }
        if (k0 > begin) __syncthreads();                                   // everyone is done with the previous piece
        #pragma unroll
        for (int u = w; u < ROWS * SEGS; u += WP) {                // one warp per (row, 256 inputs)
            const int b = u / SEGS, i = (u % SEGS) * 256 + l * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (b < B) v = *reinterpret_cast<const uint4*>(X + (size_t)b * x_stride + k0 + i);
            if (w1) {
                bf16* e = reinterpret_cast<bf16*>(&v);
                float ss = 0.f;
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const float4 f = reinterpret_cast<const float4*>(w1 + k0 + i)[m];
                    const float ff[4] = {f.x, f.y, f.z, f.w};
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const float a = float(e[4 * m + n]);
                        ss = fmaf(a, a, ss);
                        e[4 * m + n] = bf16(a * ff[n]);
                    }
                }
                #pragma unroll
                for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
                if (l == 0) part[b][k0 / 256 + u % SEGS] = ss;
            }
            *reinterpret_cast<uint4*>(&xs[b][i]) = v;
        }
        __syncthreads();
        if (r < rows)
            #pragma unroll
            for (int c = 0; c < KC / 32; ++c) {
                float t[NB][4] = {};
                const uint32_t qq[4] = {q[c].x, q[c].y, q[c].z, q[c].w};
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    uint32_t a[4];
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const uint32_t v = qq[2 * u + m / 2] >> (16 * (m & 1));
                        a[m] = pack(float((int8_t)(v & 0xff)), float((int8_t)((v >> 8) & 0xff)));
                    }
                    #pragma unroll
                    for (int n = 0; n < NB; ++n) {
                        const bf16* p = &xs[8 * n + g][32 * c + 16 * u + 2 * j];
                        mma(t[n], a, *reinterpret_cast<const uint32_t*>(p), *reinterpret_cast<const uint32_t*>(p + 8));
                    }
                }
                const __half2 s2 = *reinterpret_cast<const __half2*>(&sc[c]);
                const float s0 = __low2float(s2), s1 = __high2float(s2);
                #pragma unroll
                for (int n = 0; n < NB; ++n) {
                    acc[n][0] = fmaf(s0, t[n][0], acc[n][0]);
                    acc[n][1] = fmaf(s0, t[n][1], acc[n][1]);
                    acc[n][2] = fmaf(s1, t[n][2], acc[n][2]);
                    acc[n][3] = fmaf(s1, t[n][3], acc[n][3]);
                }
            }
    }
    if (OUT == RESIDUAL && splits > 1) {
        __shared__ int last;
        float4* mine = partial + ((size_t)group * splits * blockDim.x + threadIdx.x) * NB;
        #pragma unroll
        for (int n = 0; n < NB; ++n) mine[(size_t)split * blockDim.x * NB + n] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
        __threadfence();
        __syncthreads();                                           // this block's partial sums are visible to all
        if (threadIdx.x == 0) {
            last = atomicAdd(done + group, 1) == splits - 1;
            if (last) done[group] = 0;                             // ready for the next multiply
            __threadfence();
        }
        __syncthreads();
        if (!last) return;
        for (int i = 0; i < splits; ++i) {
            if (i == split) continue;
            #pragma unroll
            for (int n = 0; n < NB; ++n) {
                const float4 v = mine[(size_t)i * blockDim.x * NB + n];
                acc[n][0] += v.x; acc[n][1] += v.y; acc[n][2] += v.z; acc[n][3] += v.w;
            }
        }
    }
    if (r >= rows) return;
    #pragma unroll
    for (int n = 0; n < NB; ++n)
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int b = 8 * n + 2 * j + e;
            if (b >= B) continue;
            float f = 1.f / 256;                                   // the scales are stored times 256
            if (w1) {
                float ss = 0.f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) ss += part[b][i];
                f *= rsqrtf(ss * (1.f / 1024) + eps);
            }
            const float y0 = acc[n][e] * f, y1 = acc[n][2 + e] * f;
            const size_t at = (size_t)b * y_stride;
            if (OUT == SWIGLU) static_cast<bf16*>(Y)[at + r * 8 + g] = bf16(y0 / (1.f + __expf(-y0)) * y1);
            if (OUT == PLAIN) { static_cast<bf16*>(Y)[at + r * 16 + g] = bf16(y0); static_cast<bf16*>(Y)[at + r * 16 + g + 8] = bf16(y1); }
            if (OUT == RESIDUAL) {
                bf16* h = static_cast<bf16*>(Y) + at + r * 16 + g;
                h[0] = bf16(float(h[0]) + float(bf16(y0)));
                h[8] = bf16(float(h[8]) + float(bf16(y1)));
            }
            if (OUT == LOGITS) { static_cast<__half*>(Y)[at + r * 16 + g] = __float2half(y0); static_cast<__half*>(Y)[at + r * 16 + g + 8] = __float2half(y1); }
        }
}

// warps per block and splits over the inputs: as many blocks as fit on the processors at once, else the widest blocks
static void plan(int out, int rows, int I, int room, int min_wp, int& wp, int& splits) {
    int best = 0;
    wp = 8, splits = 1;
    for (int s = 1; s <= (out == RESIDUAL ? I / 256 : 1); ++s) {
        if (I / 256 % s) continue;
        for (int w = min_wp; w <= MAX_WARPS; ++w) {
            const int n = (rows + w - 1) / w * s;
            if (n <= room && (n > best || (n == best && w > wp))) best = n, wp = w, splits = s;
        }
    }
}
template <int NB, int KC>
void go(int out, const void* W, const void* s, const void* X, int xs, const void* w1, void* Y, int ys, int B, int I, int rows, float eps, void* partial,
        void* done, cudaStream_t st) {
    static const int sms = [] { int d, n; cudaGetDevice(&d); cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d); return n; }();
    int wp, splits;
    plan(out, rows, I, NB <= 2 ? 2 * sms : sms, NB <= 2 ? 2 : 4, wp, splits);
    const int n = (rows + wp - 1) / wp * splits;
#define RUN(M) if (out == M) qmm_k<NB, KC, M><<<n, 32 * wp, 0, st>>>((const uint4*)W, (const uint32_t*)s, (const bf16*)X, xs, (const float*)w1, Y, ys, B, I, rows, eps, splits, (float4*)partial, (int*)done);
    RUN(PLAIN) RUN(SWIGLU) RUN(RESIDUAL) RUN(LOGITS)
}
// rows = outputs / 16; w1 (1 + norm weight, only with I = 1024) or null; partial: 9 MB of scratch; done: 64 zeros
extern "C" int qmm(int out, const void* W, const void* s, const void* X, int xs, const void* w1, void* Y, int ys, int B, int I, int rows, float eps,
                   void* partial, void* done, cudaStream_t st) {
#define ARGS (out, W, s, X, xs, w1, Y, ys, B, I, rows, eps, partial, done, st)
    if (B <= 8) go<1, 256> ARGS;
    else if (B <= 16) go<2, 256> ARGS;
    else if (B <= 32) go<4, 256> ARGS;
    else if (B <= 64) go<8, 256> ARGS;
    else return 1;
    return cudaGetLastError();
}
