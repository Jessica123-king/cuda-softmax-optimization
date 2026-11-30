#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cstdint>
#include <cmath>
namespace {
constexpr int WARP=32, BLOCK=256;
template<bool MAX> __device__ float reduce_warp(float v) {
    for(int d=16;d;d/=2) {
        float w=__shfl_down_sync(0xffffffff,v,d);
        v=MAX?fmaxf(v,w):v+w;
    }
    return v;
}
template<typename T> __global__ void warp_softmax(const T* x,T* y,int64_t rows,int64_t cols) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    for(int64_t r=int64_t(blockIdx.x)*8+warp;r<rows;r+=int64_t(gridDim.x)*8) {
        float a[4], mx=-CUDART_INF_F; int bad=0;
        #pragma unroll
        for(int i=0;i<4;++i) {
            int c=lane+i*32;
            a[i]=c<cols?float(x[r*cols+c]):-CUDART_INF_F;
            bad|=isnan(a[i]); mx=fmaxf(mx,a[i]);
        }
        bool nan=__any_sync(0xffffffff,bad);
        mx=__shfl_sync(0xffffffff,reduce_warp<true>(mx),0);
        float sum=0;
        #pragma unroll
        for(int i=0;i<4;++i) {
            a[i]=lane+i*32<cols?expf(a[i]-mx):0.f; sum+=a[i];
        }
        sum=__shfl_sync(0xffffffff,reduce_warp<false>(sum),0);
        #pragma unroll
        for(int i=0;i<4;++i) if(lane+i*32<cols)
            y[r*cols+lane+i*32]=static_cast<T>(nan?CUDART_NAN_F:a[i]/sum);
    }
}
template<bool MAX> __device__ float reduce_block(float v,float* s) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    v=reduce_warp<MAX>(v);
    if(lane==0) s[warp]=v;
    __syncthreads();
    if(warp==0) v=reduce_warp<MAX>(lane<8?s[lane]:(MAX?-CUDART_INF_F:0.f));
    __syncthreads();
    if(threadIdx.x==0) s[0]=v;
    __syncthreads();
    float result=s[0]; __syncthreads(); return result;
}
template<typename T> __global__ void block_softmax(const T* x,T* y,int64_t rows,int64_t cols) {
    __shared__ float s[8];
    for(int64_t r=blockIdx.x;r<rows;r+=gridDim.x) {
        float mx=-CUDART_INF_F; int bad=0;
        for(int64_t c=threadIdx.x;c<cols;c+=BLOCK) {
            float v=float(x[r*cols+c]); bad|=isnan(v); mx=fmaxf(mx,v);
        }
        bool nan=__syncthreads_or(bad);
        mx=reduce_block<true>(mx,s);
        float sum=0;
        for(int64_t c=threadIdx.x;c<cols;c+=BLOCK) sum+=expf(float(x[r*cols+c])-mx);
        sum=reduce_block<false>(sum,s);
        for(int64_t c=threadIdx.x;c<cols;c+=BLOCK)
            y[r*cols+c]=static_cast<T>(nan?CUDART_NAN_F:expf(float(x[r*cols+c])-mx)/sum);
    }
}
}
at::Tensor softmax_cuda(const at::Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.dim()==2 && x.is_contiguous(),"expected contiguous 2D CUDA tensor");
    TORCH_CHECK(x.scalar_type()==at::kFloat || x.scalar_type()==at::kHalf || x.scalar_type()==at::kBFloat16,"unsupported dtype");
    TORCH_CHECK(!x.requires_grad(),"forward only");
    const c10::cuda::CUDAGuard guard(x.device());
    auto y=at::empty_like(x);
    if(!x.numel()) return y;
    int64_t rows=x.size(0), cols=x.size(1);
    int grid=static_cast<int>(std::min<int64_t>(cols<=128?(rows-1)/8+1:rows,65535));
    auto stream=at::cuda::getCurrentCUDAStream(x.get_device());
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half,at::ScalarType::BFloat16,x.scalar_type(),"softmax_cuda",[&]{
        if(cols<=128) warp_softmax<scalar_t><<<grid,BLOCK,0,stream>>>(x.data_ptr<scalar_t>(),y.data_ptr<scalar_t>(),rows,cols);
        else block_softmax<scalar_t><<<grid,BLOCK,0,stream>>>(x.data_ptr<scalar_t>(),y.data_ptr<scalar_t>(),rows,cols);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return y;
}
