#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#define C10_CUDA_CHECK(x) (x)
#define C10_CUDA_KERNEL_LAUNCH_CHECK() ((void)0)
#include "dao.cuh"
extern "C" int forward(void* X,void* W,void* Y,int B,int T,cudaStream_t stream){
 using H=__nv_bfloat16;
 constexpr int C=6144;
 ConvParamsBase p{}; p.batch=B;p.dim=C;p.seqlen=T;p.width=4;p.silu_activation=true;
 p.x_batch_stride=p.out_batch_stride=T*C;p.x_c_stride=p.out_c_stride=1;p.x_l_stride=p.out_l_stride=C;
 p.weight_c_stride=4;p.weight_width_stride=1;p.x_ptr=X;p.weight_ptr=W;p.out_ptr=Y;
 
 causal_conv1d_channellast_fwd_launch<128,4,H,H>(p,stream);
 return cudaGetLastError();
}