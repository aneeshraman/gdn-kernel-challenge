// gdn_decode: one Gated DeltaNet step per sequence, in a single pass over the state.
//
// One block handles one head, one thread handles one column v of its 128x128 state S[k][v].
// The thread keeps its whole column in registers (128 threads x 128 floats = 64 KB, the register file is 256 KB),
// so every state element is read from memory once and written once.
//
// The usual order is fade -> read S^T k -> write -> read S_new^T q. Because
//     S_new = decay*S + k delta^T,   S_new^T q = decay*(S^T q) + (k.q) delta,
// both reads can use the OLD state, in the same loop. q and k are normalized afterwards, by scaling the sums.
#include <cuda_bf16.h>
using H = __nv_bfloat16;
constexpr int D = 128;

__global__ void __launch_bounds__(D) gdn_decode_k(const H* __restrict__ qkv, const H* __restrict__ a, const H* __restrict__ b,
                                                  const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                                                  float* __restrict__ S, H* __restrict__ o, int heads) {
    __shared__ float K[D], Q[D];
    const int id = blockIdx.x, seq = id / heads, h = id % heads, v = threadIdx.x;
    const H* x = qkv + (size_t)seq * 3 * heads * D + h * D;
    float* s = S + (size_t)id * D * D + v;

    float r[D];
    #pragma unroll
    for (int i = 0; i < D; ++i) r[i] = s[i * D];

    Q[v] = float(x[v]);
    K[v] = float(x[heads * D + v]);
    const float val = float(x[2 * heads * D + v]);
    __syncthreads();

    float sk = 0.f, sq = 0.f, kk = 0.f, qq = 0.f, kq = 0.f;
    #pragma unroll
    for (int i = 0; i < D; ++i) {
        const float k = K[i], q = Q[i];
        sk = fmaf(r[i], k, sk);
        sq = fmaf(r[i], q, sq);
        kk = fmaf(k, k, kk);
        qq = fmaf(q, q, qq);
        kq = fmaf(k, q, kq);
    }

    const float at = float(a[id]) + dt_bias[h];
    const float softplus = at > 20.f ? at : log1pf(expf(at));
    const float decay = expf(-expf(A_log[h]) * softplus);
    const float beta = 1.f / (1.f + expf(-float(b[id])));
    const float rk = rsqrtf(kk + 1e-6f);
    const float rq = rsqrtf(qq + 1e-6f) * 0.08838834764831845f;       // 128^-0.5

    const float step = beta * (val - decay * rk * sk) * rk;           // delta / |k|, so that S += k_raw * step
    o[(size_t)id * D + v] = H(rq * fmaf(decay, sq, kq * step));

    #pragma unroll
    for (int i = 0; i < D; ++i) s[i * D] = fmaf(K[i], step, decay * r[i]);
}

extern "C" int launch(const H* qkv, const H* a, const H* b, const float* A_log, const float* dt_bias, float* S, H* o,
                      int B, int heads, cudaStream_t stream) {
    if (B <= 0) return 0;
    gdn_decode_k<<<B * heads, D, 0, stream>>>(qkv, a, b, A_log, dt_bias, S, o, heads);
    return cudaGetLastError();
}
