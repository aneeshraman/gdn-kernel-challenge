// Tuning variants of decode_vec: threads per head, row order, keep or re-read.
#include <cuda_bf16.h>
using H = __nv_bfloat16;
constexpr int D = 128;

__device__ __forceinline__ float4 fma4(float4 a, float b, float4 c) {
    return make_float4(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y), fmaf(a.z, b, c.z), fmaf(a.w, b, c.w));
}

// W warps share one head; lane l owns columns 4l..4l+3. INTER: warp w takes rows w, w+W, ... (neighbouring warps read
// neighbouring memory); otherwise it takes one solid group of 128/W rows. KEEP: hold the state in registers for the write.
template <int W, bool INTER, bool KEEP>
__global__ void __launch_bounds__(32 * W) gdn_decode_k(const H* __restrict__ qkv, const H* __restrict__ a, const H* __restrict__ b,
                                                  const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                                                  float* __restrict__ S, H* __restrict__ o, int heads) {
    constexpr int R = D / W, STEP = INTER ? W : 1;
    __shared__ float K[D], Q[D];
    __shared__ float4 SK[W][32], SQ[W][32];
    __shared__ float KK[W], QQ[W], KQ[W];
    const int id = blockIdx.x, seq = id / heads, h = id % heads, t = threadIdx.x, w = t / 32, l = t % 32;
    const int row0 = INTER ? w : w * R;
    const H* x = qkv + (size_t)seq * 3 * heads * D + h * D;
    float4* s = reinterpret_cast<float4*>(S + (size_t)id * D * D) + row0 * 32 + l;

    float4 r[R];
    if (KEEP) {
        #pragma unroll
        for (int i = 0; i < R; ++i) r[i] = s[i * STEP * 32];
    }
    #pragma unroll
    for (int j = t; j < D; j += 32 * W) {
        Q[j] = float(x[j]);
        K[j] = float(x[heads * D + j]);
    }
    __syncthreads();

    float4 sk = make_float4(0.f, 0.f, 0.f, 0.f), sq = sk;
    float kk = 0.f, qq = 0.f, kq = 0.f;
    const float *Kw = K + row0, *Qw = Q + row0;
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        const float k = Kw[i * STEP], q = Qw[i * STEP];
        const float4 e = KEEP ? r[i] : s[i * STEP * 32];
        sk = fma4(e, k, sk);
        sq = fma4(e, q, sq);
        kk = fmaf(k, k, kk);
        qq = fmaf(q, q, qq);
        kq = fmaf(k, q, kq);
    }
    if (W > 1) {
        SK[w][l] = sk;
        SQ[w][l] = sq;
        if (l == 0) { KK[w] = kk; QQ[w] = qq; KQ[w] = kq; }
        __syncthreads();
        sk = SK[0][l]; sq = SQ[0][l]; kk = KK[0]; qq = QQ[0]; kq = KQ[0];
        #pragma unroll
        for (int j = 1; j < W; ++j) {
            sk = fma4(SK[j][l], 1.f, sk);
            sq = fma4(SQ[j][l], 1.f, sq);
            kk += KK[j]; qq += QQ[j]; kq += KQ[j];
        }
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
    for (int i = 0; i < R; ++i) {
        const float4 e = KEEP ? r[i] : s[i * STEP * 32];
        const float k = Kw[i * STEP];
        s[i * STEP * 32] = make_float4(fmaf(k, step.x, decay * e.x), fmaf(k, step.y, decay * e.y),
                                fmaf(k, step.z, decay * e.z), fmaf(k, step.w, decay * e.w));
    }
}

extern "C" int launch(int variant, const H* qkv, const H* a, const H* b, const float* A_log, const float* dt_bias, float* S,
                      H* o, int B, int heads, cudaStream_t stream) {
    if (B <= 0) return 0;
    if (variant == 0) gdn_decode_k<1, false, false><<<B * heads, 32, 0, stream>>>(qkv, a, b, A_log, dt_bias, S, o, heads);
    if (variant == 1) gdn_decode_k<2, true, false><<<B * heads, 64, 0, stream>>>(qkv, a, b, A_log, dt_bias, S, o, heads);
    if (variant == 2) gdn_decode_k<4, true, false><<<B * heads, 128, 0, stream>>>(qkv, a, b, A_log, dt_bias, S, o, heads);
    if (variant == 3) gdn_decode_k<4, false, false><<<B * heads, 128, 0, stream>>>(qkv, a, b, A_log, dt_bias, S, o, heads);
    if (variant == 4) gdn_decode_k<8, true, false><<<B * heads, 256, 0, stream>>>(qkv, a, b, A_log, dt_bias, S, o, heads);
    if (variant == 5) gdn_decode_k<4, true, true><<<B * heads, 128, 0, stream>>>(qkv, a, b, A_log, dt_bias, S, o, heads);
    if (variant == 6) gdn_decode_k<8, true, true><<<B * heads, 256, 0, stream>>>(qkv, a, b, A_log, dt_bias, S, o, heads);
    return cudaGetLastError();
}
