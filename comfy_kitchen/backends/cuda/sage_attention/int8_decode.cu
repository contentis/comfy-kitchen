// SPDX-License-Identifier: Apache-2.0
#include "qk_int_sv_i8_cuda.cuh"
#include <stdexcept>

namespace {
constexpr int width = 256, tile = 64;
struct Cache {
    int8_t *q, *k, *v;
    float *qs, *ks, *vs;
    const int64_t* length;
    nv_bfloat16* partial;
    float* lse;
    int heads, rows, pages, page_size;
};
__global__ void decode_page(Cache c) {
    int page = blockIdx.x, batch = blockIdx.z;
    int live = min(c.page_size, int(c.length[0])-page*c.page_size);
    if (live <= 0) return;
    int64_t slab = (int64_t(batch)*c.pages+page)*c.heads;
    int qstride = c.rows*width, kstride = c.page_size*width;
    qk_int_sv_i8_attn_body<false,tile,tile,16,tile,width,DataType::kInt8,
        QuantGranularity::kPerThread,QuantGranularity::kPerThread,float,false,nv_bfloat16,
        ComputeUnit::kCudaCore,MaskMode::kNone,true,true,false,false,true,false,uint32_t,true>(
        c.q+int64_t(batch)*c.heads*qstride,c.k+slab*kstride,c.v+slab*kstride,
        c.partial+slab*qstride,c.lse+slab*c.rows,c.qs+batch*c.heads*tile,
        c.ks+slab*(c.page_size/16),c.vs+slab*width,nullptr,nullptr,
        0,0,0,0,0,c.rows,live,1,0,width,qstride,0,width,kstride,0,kstride,c.page_size,
        0,width,qstride,0.0625f,nullptr);
}
__global__ void merge_pages(Cache c,nv_bfloat16* output,float* lse,int seq) {
    int row = blockIdx.x%c.rows, head = blockIdx.x/c.rows%c.heads;
    int batch = blockIdx.x/(c.rows*c.heads), d = threadIdx.x;
    int live = min(c.pages,int((c.length[0]+c.page_size-1)/c.page_size));
    int64_t first = ((int64_t(batch)*c.pages)*c.heads+head)*c.rows+row;
    int stride = c.heads*c.rows;
    __shared__ float maximum;
    if (!d) {
        float peak = -INFINITY;
        for (int p=0;p<live;++p) peak=fmaxf(peak,c.lse[first+int64_t(p)*stride]);
        maximum=peak;
    }
    __syncthreads();
    float denom=0, sum=0;
    for (int p=0;p<live;++p) {
        int64_t i=first+int64_t(p)*stride;
        float w=exp2f(c.lse[i]-maximum);
        denom+=w;
        sum=fmaf(w,float(c.partial[i*width+d]),sum);
    }
    int groups=c.rows/seq, total_heads=c.heads*groups;
    int h=head*groups+row/seq, token=row%seq;
    output[((int64_t(batch)*seq+token)*total_heads+h)*width+d]=nv_bfloat16(denom>0?sum/denom:0);
    if (!d) lse[(int64_t(batch)*total_heads+h)*seq+token]=
        denom>0?(maximum+log2f(denom))*0.6931471805599453f:-INFINITY;
}
}

extern "C" void launch_int8_decode(int8_t* q,int8_t* k,int8_t* v,float* qs,float* ks,float* vs,
    const int64_t* lengths,void* partial,float* lse,void* out,float* out_lse,
    int batch,int heads,int rows,int pages,int page_size,int seq,cudaStream_t stream) {
    Cache c{q,k,v,qs,ks,vs,lengths,static_cast<nv_bfloat16*>(partial),lse,heads,rows,pages,page_size};
    decode_page<<<dim3(pages,heads,batch),dim3(32,4),3*tile*width,stream>>>(c);
    merge_pages<<<batch*heads*rows,width,0,stream>>>(c,static_cast<nv_bfloat16*>(out),out_lse,seq);
    auto status=cudaGetLastError();
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
