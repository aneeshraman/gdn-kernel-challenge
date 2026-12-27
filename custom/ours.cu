#include <cuda_bf16.h>
using H=__nv_bfloat16;
constexpr int C=6144;
__device__ float readx(const H*x,int t,int c){return t<0?0.f:float(x[t*C+c]);}
__device__ H act(float a){return H(a/(1.f+expf(-a)));}
__global__ void conv(const H*X,const H*w,H*Y,int T,int B){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int b=blockIdx.y;
    const H*x=X+b*T*C;
    H*y=Y+b*T*C;
    int c=i%C,t=i/C*4;
    float v[7],k[4];
    #pragma unroll
    for(int j=0;j<7;j++)v[j]=t+j-3<T?readx(x,t+j-3,c):0.f;
    #pragma unroll
    for(int j=0;j<4;j++)k[j]=float(w[4*c+j]);
    #pragma unroll
    for(int r=0;r<4;r++){
        float a=0;
        #pragma unroll
        for(int j=0;j<4;j++)a+=v[r+j]*k[j];
        if(t+r<T)y[(t+r)*C+c]=act(a);
    }
}
extern "C" int launch(H*x,H*w,H*y,int B,int T,cudaStream_t stream){
    conv<<<dim3(((T+3)/4)*C/256,B),256,0,stream>>>(x,w,y,T,B);
    return cudaGetLastError();
}
