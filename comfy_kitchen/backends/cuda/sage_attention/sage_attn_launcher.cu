// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
#include "qk_int_sv_i8_cuda.cuh"
#include <algorithm>
#include <atomic>
#include <climits>
#include <stdexcept>
#include <string>

namespace {
void require_cuda(cudaError_t result, const std::string& prefix) {
    if (result != cudaSuccess) throw std::runtime_error(prefix + cudaGetErrorString(result));
}

int device_attribute(int device, cudaDeviceAttr attribute) {
    int value;
    require_cuda(cudaDeviceGetAttribute(&value,attribute,device),"sage_attn device query failed: ");
    return value;
}

int current_device() {
    int device;
    require_cuda(cudaGetDevice(&device),"sage_attn device query failed: ");
    return device;
}

int architecture() {
    static std::atomic<int> cache[64]{};
    int device = current_device();
    bool cached = device >= 0 && device < 64;
    int sm = cached ? cache[device].load(std::memory_order_relaxed) : 0;
    if (!sm) {
        sm = 10*device_attribute(device,cudaDevAttrComputeCapabilityMajor) +
            device_attribute(device,cudaDevAttrComputeCapabilityMinor);
        if (cached) cache[device].store(sm,std::memory_order_relaxed);
    }
    return sm;
}

struct Attention {
    int8_t *q, *k, *v;
    void* out;
    float *qs, *ks, *vs;
    const void* mask;
    const float* bias;
    int64_t mb,mh,mq,mk;
    int mask_type,batch,queries,keys,heads,groups;
    int64_t qb,qh,kb,kh,vb,vh,ob,oh;
    int qn,kn,vd,on;
    float scale;
    int dtype;
    bool wide;
    cudaStream_t stream;

    template<int D, int K, int Q, MaskMode Mode, bool Fuse, class T, class Offset>
    void submit() const {
        constexpr int warp_q = D == 64 ? 32 : 16;
        constexpr int shared = D * ((Q + 2*K > 2*Q) ? Q + 2*K : 2*Q);
        auto kernel = qk_int_sv_i8_attn_kernel<Q,K,warp_q,K,D,DataType::kInt8,
            QuantGranularity::kPerThread,QuantGranularity::kPerThread,float,false,T,
            ComputeUnit::kCudaCore,Mode,false,true,false,false,Fuse,Offset>;
        auto status = cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);
        if (status != cudaSuccess)
            require_cuda(status,"sage_attn failed to request " + std::to_string(shared) +
                                " bytes of dynamic shared memory: ");
        kernel<<<dim3(div_ceil(queries,Q),heads,batch),dim3(32,Q/warp_q),shared,stream>>>(
            q,k,v,static_cast<T*>(out),nullptr,qs,ks,vs,nullptr,mask,mb,mh,mq,mk,mask_type,
            queries,keys,groups,qb,qn,qh,kb,kn,kh,vb,vh,vd,ob,on,oh,scale,bias);
        require_cuda(cudaGetLastError(),"sage_attn kernel launch failed: ");
    }

    template<int D, int K, int Q, MaskMode Mode, bool Fuse = true>
    void launch() const {
        if (dtype == 1) {
            if (wide) submit<D,K,Q,Mode,Fuse,half,uint64_t>();
            else submit<D,K,Q,Mode,Fuse,half,uint32_t>();
        } else {
            if (wide) submit<D,K,Q,Mode,Fuse,nv_bfloat16,uint64_t>();
            else submit<D,K,Q,Mode,Fuse,nv_bfloat16,uint32_t>();
        }
    }

    template<int D>
    void dispatch(int tile) const {
        if (mask && mq) launch<D,64,128,MaskMode::kCustom>();
        else if (mask) launch<D,64,128,MaskMode::kCustomKey>();
        else {
            if constexpr (D != 64) {
                if (tile == 128) {
                    launch<D,128,128,MaskMode::kNone>();
                    return;
                }
            }
            if (keys <= 512) launch<D,64,128,MaskMode::kNone,false>();
            else launch<D,64,128,MaskMode::kNone>();
        }
    }
};

bool between(int value, int lo, int hi) { return value >= lo && value <= hi; }
bool ampere(int sm) { return between(sm,80,88); }

bool narrow_query_tile(const Attention& a) {
    bool image_shape = a.heads <= 32 && between(a.queries,4096,4608) && between(a.keys,4096,4608);
    if (a.keys > 40960 && !image_shape) return false;
    int sm = architecture();
    if (ampere(sm) && a.keys <= 40960) return true;
    if (sm / 10 != 12 || !image_shape) return false;
    if (a.heads < 30) return true;
    int sms = device_attribute(current_device(),cudaDevAttrMultiProcessorCount);
    int64_t bh = int64_t(a.batch)*a.heads;
    return div_ceil(bh * div_ceil(a.queries,64),int64_t(sms)) <
        2 * div_ceil(bh * div_ceil(a.queries,128),int64_t(sms));
}

template<class T>
__global__ void prepare(const T* mask, float* packed, int length, int heads,
                        int64_t sb, int64_t sh, int64_t sk) {
    int tile = blockIdx.x, tiles = gridDim.x, t = threadIdx.x, key = tile*128+t;
    float x = -CUDART_INF_F;
    if (key < length) {
        T value = mask[blockIdx.z*sb+blockIdx.y*sh+key*sk];
        if constexpr (std::is_same_v<T,uint8_t>) x = value ? 0.f : x;
        else if (isfinite(float(value))) x = float(value);
    }
    packed += (int64_t(blockIdx.z)*heads+blockIdx.y) * ((tiles*129+3)&~3);
    packed[key] = x;
    __shared__ float first;
    if (!t) first = x;
    __syncthreads();
    bool constant = __syncthreads_and(x == first);
    if (!t)
        packed[tiles*128+tile] = constant ? x : CUDART_NAN_F;
}
}

extern "C" void launch_sage_attn_kernel(
    const void* q, const void* k, const void* v, void* out,
    const void* qs, const void* ks, const void* vs, const void* mask,
    int64_t mb, int64_t mh, int64_t mq, int64_t mk, int mask_type, int tile,
    int b, int nq, int nk, int h, int hk, int d,
    int64_t qb, int qn, int64_t qh, int64_t kb, int kn, int64_t kh,
    int64_t vb, int64_t vh, int vd, int64_t ob, int on, int64_t oh,
    float scale, int dtype, cudaStream_t stream, const float* bias) {
    if (tile != 64 && tile != 128) throw std::runtime_error("sage_attn: cta_k must be 64 or 128");
    if (tile == 128 && (d == 64 || (mask && !bias)))
        throw std::runtime_error("sage_attn: cta_k 128 requires unmasked head_dim 128/256 or a prepared key mask");
    if (std::max({int64_t(nq)*qn,int64_t(nk)*kn,int64_t(d)*vd,int64_t(nq)*on}) > INT_MAX)
        throw std::overflow_error("sage_attn: within-head offsets exceed int32 range; reduce sequence length");
    bool wide = int64_t(b-1)*std::max({qb,kb,vb,ob}) > UINT32_MAX ||
        int64_t(h-1)*std::max(qh,oh) > UINT32_MAX || int64_t(hk-1)*std::max(kh,vh) > UINT32_MAX;
    auto bytes = [](const void* x) { return static_cast<int8_t*>(const_cast<void*>(x)); };
    auto floats = [](const void* x) { return static_cast<float*>(const_cast<void*>(x)); };
    Attention a{bytes(q),bytes(k),bytes(v),out,floats(qs),floats(ks),floats(vs),mask,bias,
        mb,mh,mq,mk,mask_type,b,nq,nk,h,h/hk,qb,qh,kb,kh,vb,vh,ob,oh,qn,kn,vd,on,scale,dtype,wide,stream};
    if (bias) {
        if (d == 64 && tile == 64) a.launch<64,64,128,MaskMode::kPreparedKey>();
        else if (d == 256 && tile == 128) a.launch<256,128,128,MaskMode::kPreparedKey>();
        else if (d == 128 && tile == 128) {
            int sm = architecture();
            if (sm >= 100 || ampere(sm) || (sm == 89 && between(nq,4096,16896) && between(nk,4096,16896)))
                a.launch<128,128,64,MaskMode::kPreparedKey>();
            else a.launch<128,128,128,MaskMode::kPreparedKey>();
        } else throw std::runtime_error("sage_attn: incompatible head dimension or tile size for prepared mask");
    } else if (d == 64) a.dispatch<64>(tile);
    else if (d == 128) {
        if (!mask && tile == 128 && narrow_query_tile(a)) a.launch<128,128,64,MaskMode::kNone>();
        else a.dispatch<128>(tile);
    } else if (d == 256) a.dispatch<256>(tile);
    else throw std::runtime_error("sage_attn: unsupported head_dim " + std::to_string(d));
}

extern "C" void launch_sage_prepare_key_mask(const void* mask, float* packed, int b, int h, int n,
    int64_t sb, int64_t sh, int64_t sk, int dtype, cudaStream_t stream) {
    dim3 grid(div_ceil(n,128),h,b);
    auto launch = [&](auto* input) {
        prepare<<<grid,128,0,stream>>>(input,packed,n,h,sb,sh,sk);
    };
    switch (dtype) {
        case 0: launch(static_cast<const float*>(mask)); break;
        case 1: launch(static_cast<const half*>(mask)); break;
        case 2: launch(static_cast<const nv_bfloat16*>(mask)); break;
        case 3: launch(static_cast<const uint8_t*>(mask)); break;
        default: throw std::runtime_error("sage_prepare_key_mask: unsupported dtype");
    }
    require_cuda(cudaGetLastError(),"sage_prepare_key_mask launch failed: ");
}
