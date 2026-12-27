// gdn_decode: one Gated DeltaNet step per sequence.
//
// Almost all the time goes on moving the state (512 sequences x 16 heads x 64 KB = 512 MB, read and written), so the
// kernel is built around touching main memory once per element in each direction.
//
// 1. One pass. The rule is: fade, read S^T k, write, then read S_new^T q. Since
//        S_new = decay*S + k delta^T,   S_new^T q = decay*(S^T q) + (k.q) delta,
//    both reads can use the OLD state in one loop. q and k are normalized afterwards by scaling the sums.
// 2. The write loop reads the state again, but by then that head is in the L2 cache, so it costs no main-memory traffic.
// 3. 16-byte accesses: one block of 128 threads per head; warp w takes rows 32w..32w+31 and lane l takes the 4
//    neighbouring columns 4l..4l+3. The 4 warps' partial sums are combined through shared memory.
#include <cuda_bf16.h>
using bf16 = __nv_bfloat16;
constexpr int D = 128, WARPS = 4, ROWS = D / WARPS, THREADS = 32 * WARPS;

// a*b + c on 4 columns
__device__ __forceinline__ float4 fma4(float4 a, float b, float4 c) {
    return make_float4(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y), fmaf(a.z, b, c.z), fmaf(a.w, b, c.w));
}

__global__ void __launch_bounds__(THREADS) gdn_decode_k(
    const bf16* __restrict__ qkv, const bf16* __restrict__ a, const bf16* __restrict__ b, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, float* __restrict__ S, bf16* __restrict__ o, int heads, int ab_stride) {
    __shared__ float K[D], Q[D];
    __shared__ float4 SK[WARPS][32], SQ[WARPS][32];
    __shared__ float KK[WARPS], QQ[WARPS], KQ[WARPS];
    const int id = blockIdx.x, seq = id / heads, h = id % heads;
    const int t = threadIdx.x, w = t / 32, l = t % 32;
    const bf16* x = qkv + (size_t)seq * 3 * heads * D + h * D;                  // this head's q; k and v follow
    float4* s = reinterpret_cast<float4*>(S + (size_t)id * D * D) + w * ROWS * 32 + l;

    Q[t] = float(x[t]);
    K[t] = float(x[heads * D + t]);
    __syncthreads();

    // read: S^T k and S^T q with the raw k and q, plus the lengths and k.q
    float4 sk = make_float4(0.f, 0.f, 0.f, 0.f), sq = sk;
    float kk = 0.f, qq = 0.f, kq = 0.f;
    const float *Kw = K + w * ROWS, *Qw = Q + w * ROWS;
    #pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        const float k = Kw[i], q = Qw[i];
        const float4 e = s[i * 32];
        sk = fma4(e, k, sk);
        sq = fma4(e, q, sq);
        kk = fmaf(k, k, kk);
        qq = fmaf(q, q, qq);
        kq = fmaf(k, q, kq);
    }
    SK[w][l] = sk;
    SQ[w][l] = sq;
    if (l == 0) { KK[w] = kk; QQ[w] = qq; KQ[w] = kq; }
    __syncthreads();
    sk = SK[0][l]; sq = SQ[0][l]; kk = KK[0]; qq = QQ[0]; kq = KQ[0];
    #pragma unroll
    for (int j = 1; j < WARPS; ++j) {
        sk = fma4(SK[j][l], 1.f, sk);
        sq = fma4(SQ[j][l], 1.f, sq);
        kk += KK[j]; qq += QQ[j]; kq += KQ[j];
    }

    // gates
    const float at = float(a[(size_t)seq * ab_stride + h]) + dt_bias[h];
    const float softplus = at > 20.f ? at : log1pf(expf(at));
    const float decay = expf(-expf(A_log[h]) * softplus);
    const float beta = 1.f / (1.f + expf(-float(b[(size_t)seq * ab_stride + h])));
    const float rk = rsqrtf(kk + 1e-6f), rq = rsqrtf(qq + 1e-6f) * 0.08838834764831845f;       // 128^-0.5

    // step = delta / |k|, so that the write is S = decay*S + k_raw * step
    const bf16* v = x + 2 * heads * D + 4 * l;
    const float c0 = beta * rk, c1 = -decay * rk;
    const float4 step = make_float4(c0 * fmaf(c1, sk.x, float(v[0])), c0 * fmaf(c1, sk.y, float(v[1])),
                                    c0 * fmaf(c1, sk.z, float(v[2])), c0 * fmaf(c1, sk.w, float(v[3])));
    if (w == 0) {
        bf16* out = o + (size_t)id * D + 4 * l;
        out[0] = bf16(rq * fmaf(decay, sq.x, kq * step.x));
        out[1] = bf16(rq * fmaf(decay, sq.y, kq * step.y));
        out[2] = bf16(rq * fmaf(decay, sq.z, kq * step.z));
        out[3] = bf16(rq * fmaf(decay, sq.w, kq * step.w));
    }
    #pragma unroll
    for (int i = 0; i < ROWS; ++i) {
        const float4 e = s[i * 32];
        const float k = Kw[i];
        s[i * 32] = make_float4(fmaf(k, step.x, decay * e.x), fmaf(k, step.y, decay * e.y),
                                fmaf(k, step.z, decay * e.z), fmaf(k, step.w, decay * e.w));
    }
}

extern "C" int gdn_decode_launch(const bf16* qkv, const bf16* a, const bf16* b, const float* A_log, const float* dt_bias,
                                 float* S, bf16* o, int B, int heads, int ab_stride, cudaStream_t stream) {
    if (B <= 0) return 0;
    gdn_decode_k<<<B * heads, THREADS, 0, stream>>>(qkv, a, b, A_log, dt_bias, S, o, heads, ab_stride);
    return cudaGetLastError();
}
