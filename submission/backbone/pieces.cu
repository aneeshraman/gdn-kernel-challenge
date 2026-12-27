// The loops of a prefill over the pieces of the prompt.
//
// Each layer runs through the prompt in pieces whose intermediate results fit in the L2 cache. A kernel needs only 5 to 100 us for
// one piece, and there are thousands of them. Python can't launch them that fast on every machine, so the loops are here.
// cut[0..k] are the borders of the k pieces, in time steps (mixer, attention) or rows (MLP); rows are time-major.
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
using bf16 = __nv_bfloat16;
constexpr int H = 1024, WIDTH = 3584, C = 6144, Z = 2048, WIDE = C + Z + 32, QKV = 5120;     // merged rows: [qkv | z | a | b]

extern "C" {
int norm8(const void* h, const void* w, void* q, void* t, int N, float eps, cudaStream_t s);
int mul8(const void* X, const void* W, void* Y, int N, int in, int out, cudaStream_t s);
int swiglu8(const void* Y, const void* t, const void* rg, const void* ru, void* q, void* td, int N, cudaStream_t s);
int add8(void* h, const void* Y, const void* t, const void* r, int N, cudaStream_t s);
int launch(const void* x, const void* scale, const void* r, const void* w, void* y, void* s, const void* p, int B, int T, int stride, cudaStream_t stream);
int gdn_prefill_launch(const bf16* qkv, const int* a, const int* b, const float* scale, const float* r, const float* A_log, const float* dt_bias,
                       float* state, bf16* o, int B, int T, int heads, int ab_stride, int resume, cudaStream_t stream);
int gated_rmsnorm_launch(const void* x, const void* z, const void* t, const void* r, const void* w, void* y, int n, float eps, int zs, cudaStream_t s);
void attn_in8(const int* y, const float* t, const float* r, const void* qw, const void* kw, const void* cs, void* Q, void* K, void* V, void* G,
              int n, int B, int T, int cap, int t0, float eps, cudaStream_t s);
void attn_out(const void* O, const void* g, int stride, int step, void* Y, int n, int B, int T, int t0, cudaStream_t s);
}

// h[n, H] += y[n, Z] W[H, Z]^T in bf16
static int add_out(bf16* h, const bf16* y, const bf16* W, int n, cudaStream_t s) {
    static cublasHandle_t handle = [] { cublasHandle_t c = nullptr; cublasCreate(&c); return c; }();
    const float one = 1.f;
    if (cublasSetStream(handle, s)) return -1;
    return cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, H, n, Z, &one, W, CUDA_R_16BF, Z, y, CUDA_R_16BF, Z, &one, h, CUDA_R_16BF, H,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

extern "C" {
// h += down(silu(gate(x)) * up(x)), x = norm(h)
int mlp_pieces(bf16* h, const int* cut, int k, int group, const float* norm, const int8_t* W, const float* r, const int8_t* Wd, const float* rd,
               int8_t* x8, float* t, int* y, int8_t* d8, float* td, float eps, cudaStream_t s) {
    int bad = 0;
    for (int i = 0; i < k; i += group) {                               // "down" makes few numbers per row, so it takes a group of pieces at once
        const int e = std::min(k, i + group), p0 = cut[i], n = cut[e] - p0;
        for (int j = i; j < e; ++j) {
            const int p = cut[j], m = cut[j + 1] - p;
            bad |= norm8(h + (size_t)p * H, norm, x8, t, m, eps, s) | mul8(x8, W, y, m, H, 2 * WIDTH, s)
                 | swiglu8(y, t, r, r + WIDTH, d8 + (size_t)(p - p0) * WIDTH, td + (p - p0), m, s);
        }
        bad |= mul8(d8, Wd, y, n, WIDTH, H, s) | add8(h + (size_t)p0 * H, y, td, rd, n, s);
    }
    return bad;
}

// h += out(rmsnorm(delta rule(conv(qkv)), z)), [qkv | z | a | b] = W norm(h). The state S and the last 4 inputs of the convolution
// pass from piece to piece.
int mixer_pieces(bf16* h, const int* cut, int k, int group, int B, const float* norm, const int8_t* W, const float* r, const bf16* conv_w,
                 const float* A, const float* dt, const float* nw, const bf16* Wo, bf16* conv_state, float* S,
                 int8_t* x8, float* t, int* wide, bf16* qkv, bf16* o, bf16* y, bf16* tail, float eps, cudaStream_t s) {
    int bad = 0;
    bf16* state = nullptr;
    for (int i = 0, t0 = 0; i < k; ++i) {
        const int p = cut[i], T = cut[i + 1] - p, n = T * B;
        const bf16* last = state;
        state = i == k - 1 ? conv_state : tail + (size_t)(i & 1) * B * C * 4;
        bad |= norm8(h + (size_t)p * B * H, norm, x8, t, n, eps, s) | mul8(x8, W, wide, n, H, WIDE, s)
             | launch(wide, t, r, conv_w, qkv, state, last, B, T, WIDE, s)
             | gdn_prefill_launch(qkv, wide + C + Z, wide + C + Z + 16, t, r + C + Z, A, dt, S, o, B, T, 16, WIDE, i > 0, s)
             | gated_rmsnorm_launch(o, wide + C, t, r + C, nw, y + (size_t)(p - t0) * B * Z, n * 16, eps, WIDE, s);
        if (i == k - 1 || (i + 1) % group == 0) {
            bad |= add_out(h + (size_t)t0 * B * H, y, Wo, (cut[i + 1] - t0) * B, s);
            t0 = cut[i + 1];
        }
    }
    return bad;
}

// Before attention: queries, keys and values with their norms and rotations, and the output gates G
int attn_in_pieces(const bf16* h, const int* cut, int k, int B, int T, int cap, const float* norm, const int8_t* W, const float* r,
                   const float* qn, const float* kn, const float* cs, bf16* Q, bf16* K, bf16* V, bf16* G, int8_t* x8, float* t, int* y,
                   float eps, cudaStream_t s) {
    int bad = 0;
    for (int i = 0; i < k; ++i) {
        const int p = cut[i], n = (cut[i + 1] - p) * B;
        bad |= norm8(h + (size_t)p * B * H, norm, x8, t, n, eps, s) | mul8(x8, W, y, n, H, QKV, s);
        attn_in8(y, t, r, qn, kn, cs, Q, K, V, G + (size_t)p * B * Z, n, B, T, cap, p, eps, s);
    }
    return bad;
}

// After attention: h += out(O * sigmoid(G))
int attn_out_pieces(bf16* h, const int* cut, int k, int B, int T, const bf16* O, const bf16* G, const bf16* Wo, bf16* y, cudaStream_t s) {
    int bad = 0;
    for (int i = 0; i < k; ++i) {
        const int p = cut[i], n = (cut[i + 1] - p) * B;
        attn_out(O, G + (size_t)p * B * Z, Z, 256, y, n, B, T, p, s);
        bad |= add_out(h + (size_t)p * B * H, y, Wo, n, s);
    }
    return bad;
}
}
