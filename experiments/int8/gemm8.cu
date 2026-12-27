// 8-bit matrix multiplies through NVIDIA's cuBLAS, to see how much faster than bf16 they are.
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <stdint.h>
static cublasHandle_t H() { static cublasHandle_t h = [] { cublasHandle_t x; cublasCreate(&x); return x; }(); return h; }
static cublasLtHandle_t L() { static cublasLtHandle_t h = [] { cublasLtHandle_t x; cublasLtCreate(&x); return x; }(); return h; }

// Y[n, o] = sum_i X[n, i] W[o, i], row-major. Column-major view: Y^T (o x n) = W (stored i x o, so transposed) * X^T (i x n)
extern "C" int int8_gemm(const void* X, const void* W, void* Y, int N, int I, int O, cudaStream_t s) {
    cublasSetStream(H(), s);
    const int32_t one = 1, zero = 0;
    return cublasGemmEx(H(), CUBLAS_OP_T, CUBLAS_OP_N, O, N, I, &one, W, CUDA_R_8I, I, X, CUDA_R_8I, I, &zero, Y, CUDA_R_32I, O,
                        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
extern "C" int bf16_gemm(const void* X, const void* W, void* Y, int N, int I, int O, cudaStream_t s) {
    cublasSetStream(H(), s);
    const float one = 1, zero = 0;
    return cublasGemmEx(H(), CUBLAS_OP_T, CUBLAS_OP_N, O, N, I, &one, W, CUDA_R_16BF, I, X, CUDA_R_16BF, I, &zero, Y, CUDA_R_16BF, O,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
// fp8 (e4m3) operands, bf16 result
extern "C" int fp8_gemm(const void* X, const void* W, void* Y, const void* scale1, int N, int I, int O, cudaStream_t s) {
    struct Plan { int N, I, O; cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulHeuristicResult_t r; void* ws; bool ok; };
    static Plan plans[32]; static int np = 0;
    Plan* p = nullptr;
    for (int i = 0; i < np; ++i) if (plans[i].N == N && plans[i].I == I && plans[i].O == O) p = &plans[i];
    if (!p) {
        p = &plans[np++]; *p = {N, I, O};
        cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t t = CUBLAS_OP_T, n = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof t);
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &n, sizeof n);
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale1, sizeof scale1);
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale1, sizeof scale1);
        cublasLtMatrixLayoutCreate(&p->a, CUDA_R_8F_E4M3, I, O, I);
        cublasLtMatrixLayoutCreate(&p->b, CUDA_R_8F_E4M3, I, N, I);
        cublasLtMatrixLayoutCreate(&p->c, CUDA_R_16BF, O, N, O);
        cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
        size_t ws = 1 << 28; cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws);
        int got = 0;
        cublasLtMatmulAlgoGetHeuristic(L(), p->op, p->a, p->b, p->c, p->c, pref, 1, &p->r, &got);
        p->ok = got > 0;
        p->ws = nullptr; if (p->ok && p->r.workspaceSize) cudaMalloc(&p->ws, p->r.workspaceSize);
    }
    if (!p->ok) return -1;
    const float one = 1, zero = 0;
    return cublasLtMatmul(L(), p->op, &one, W, p->a, X, p->b, &zero, Y, p->c, Y, p->c, &p->r.algo, p->ws, p->r.workspaceSize, s);
}
// what must follow an int8 multiply: Y32 * scale[row] * scale[output] -> bf16
__global__ void scale_k(const int* __restrict__ Y, const float* __restrict__ sx, const float* __restrict__ sw, __nv_bfloat16* __restrict__ out, int O) {
    const int n = blockIdx.x, o0 = blockIdx.y * 1024 + threadIdx.x * 4;
    if (o0 >= O) return;
    const int4 y = *reinterpret_cast<const int4*>(Y + (size_t)n * O + o0);
    const float4 w = *reinterpret_cast<const float4*>(sw + o0);
    const float s = sx[n];
    const __nv_bfloat162 a = __floats2bfloat162_rn(y.x * s * w.x, y.y * s * w.y), b = __floats2bfloat162_rn(y.z * s * w.z, y.w * s * w.w);
    *reinterpret_cast<uint2*>(out + (size_t)n * O + o0) = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}
extern "C" int scale_out(const void* Y, const void* sx, const void* sw, void* out, int N, int O, cudaStream_t s) {
    scale_k<<<dim3(N, (O + 1023) / 1024), 256, 0, s>>>((const int*)Y, (const float*)sx, (const float*)sw, (__nv_bfloat16*)out, O);
    return cudaGetLastError();
}
