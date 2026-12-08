// SPDX-License-Identifier: Apache-2.0
#include "turing_gemm.cuh"
extern "C" bool launch_cutlass_turing_int4_dequant(const void* a,const void* b,const void* xs,
    const void* ws,const void* bias,void* out,int64_t m,int64_t n,int64_t k,int dtype,cudaStream_t stream) {
#ifdef COMFY_HAVE_CUTLASS
    return comfy::turing::launch<4>(a,b,xs,ws,bias,out,m,n,k,dtype,false,stream);
#else
    return false;
#endif
}
