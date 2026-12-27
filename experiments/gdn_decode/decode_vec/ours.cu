// gdn_decode with 16-byte memory accesses. Same math as decode_reg (one pass, whole head in registers), but split so
// that each thread reads 4 neighbouring columns at once: warp w holds rows 32w..32w+31, lane l holds columns 4l..4l+3.
// A column is now spread over 4 warps, so the partial sums are combined through shared memory.
#include <cuda_bf16.h>
using H = __nv_bfloat16;
constexpr int D = 128;

__device__ __forceinline__ float4 fma4(float4 a, float b, float4 c) {
    return make_float4(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y), fmaf(a.z, b, c.z), fmaf(a.w, b, c.w));
}

template <bool KEEP>
__global__ void __launch_bounds__(D) gdn_decode_k(const H* __restrict__ qkv, const H* __restrict__ a, const H* __restrict__ b,
                                                  const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                                                  float* __restrict__ S, H* __restrict__ o, int heads) {
    __shared__ float K[D], Q[D];
    __shared__ float4 SK[4][32], SQ[4][32];
    __shared__ float KK[4], QQ[4], KQ[4];
    const int id = blockIdx.x, seq = id / heads, h = id % heads, t = threadIdx.x, w = t / 32, l = t % 32;
    const H* x = qkv + (size_t)seq * 3 * heads * D + h * D;
    float4* s = reinterpret_cast<float4*>(S + (size_t)id * D * D) + w * 32 * 32 + l;

    float4 r[32];
    if (KEEP) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) r[i] = s[i * 32];
    }
    Q[t] = float(x[t]);
    K[t] = float(x[heads * D + t]);
    __syncthreads();

    float4 sk = make_float4(0.f, 0.f, 0.f, 0.f), sq = sk;
    float kk = 0.f, qq = 0.f, kq = 0.f;
    const float *Kw = K + w * 32, *Qw = Q + w * 32;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float k = Kw[i], q = Qw[i];
        const float4 e = KEEP ? r[i] : s[i * 32];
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
    for (int j = 1; j < 4; ++j) {
        sk = fma4(SK[j][l], 1.f, sk);
        sq = fma4(SQ[j][l], 1.f, sq);
        kk += KK[j]; qq += QQ[j]; kq += KQ[j];
    }

    const float at = float(a[id]) + dt_bias[h];
    const float softplus = at > 20.f ? at : log1pf(expf(at));
    const float decay = expf(-expf(A_log[h]) * softplus);
    const float beta = 1.f / (1.f + expf(-float(b[id])));
    const float rk = rsqrtf(kk + 1e-6f), rq = rsqrtf(qq + 1e-6f) * 0.08838834764831845f;       // 128^-0.5

    const H* vp = x + 2 * heads * D + 4 * l;
    const float c0 = beta * rk, c1 = -decay * rk;
    const float4 step = make_float4(c0 * fmaf(c1, sk.x, float(vp[0])), c0 * fmaf(c1, sk.y, float(vp[1])),
                                    c0 * fmaf(c1, sk.z, float(vp[2])), c0 * fmaf(c1, sk.w, float(vp[3])));
    if (w == 0) {
        H* op = o + (size_t)id * D + 4 * l;
        op[0] = H(rq * fmaf(decay, sq.x, kq * step.x));
        op[1] = H(rq * fmaf(decay, sq.y, kq * step.y));
        op[2] = H(rq * fmaf(decay, sq.z, kq * step.z));
        op[3] = H(rq * fmaf(decay, sq.w, kq * step.w));
    }
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float4 e = KEEP ? r[i] : s[i * 32];
        const float k = Kw[i];
        s[i * 32] = make_float4(fmaf(k, step.x, decay * e.x), fmaf(k, step.y, decay * e.y),
                                fmaf(k, step.z, decay * e.z), fmaf(k, step.w, decay * e.w));
    }
}

// Speed limit: read every state element once, write it once, and nothing else.
__global__ void __launch_bounds__(D) rewrite_k(float* __restrict__ S) {
    float4* s = reinterpret_cast<float4*>(S + (size_t)blockIdx.x * D * D) + threadIdx.x;
    #pragma unroll 8
    for (int i = 0; i < 32; ++i) {
        const float4 e = s[i * 128];
        s[i * 128] = make_float4(e.x * .99f, e.y * .99f, e.z * .99f, e.w * .99f);
    }
}

extern "C" int launch(int variant, const H* qkv, const H* a, const H* b, const float* A_log, const float* dt_bias, float* S,
                      H* o, int B, int heads, cudaStream_t stream) {
    if (B <= 0) return 0;
    if (variant == 0) gdn_decode_k<true><<<B * heads, D, 0, stream>>>(qkv, a, b, A_log, dt_bias, S, o, heads);
    if (variant == 1) gdn_decode_k<false><<<B * heads, D, 0, stream>>>(qkv, a, b, A_log, dt_bias, S, o, heads);
    if (variant == 2) rewrite_k<<<B * heads, D, 0, stream>>>(S);
    return cudaGetLastError();
}
