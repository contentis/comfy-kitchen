// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdio>
#include "../sage_attention/cp_async.cuh"
#include "../sage_attention/mma.cuh"

namespace comfy::svdquant {
constexpr int kGroupSize = 64, kInt4Max = 7, kMPad = 256;

__device__ __forceinline__ int8_t pack_int4_pair(int low, int high) {
    return int8_t((low & 15) + 16 * (high & 15));
}

__device__ __forceinline__ void unpack_int4_pair(int8_t packed, int& low, int& high) {
    low = ((packed & 15) ^ 8) - 8;
    high = int(packed) >> 4;
}

template<bool Maximum>
__device__ __forceinline__ float reduce(float x, int width) {
#pragma unroll
    for (int step = width >> 1; step; step >>= 1) {
        auto y = __shfl_xor_sync(~0u, x, step);
        if constexpr (Maximum)
            x = fmaxf(x, y);
        else
            x += y;
    }
    return x;
}

__device__ __forceinline__ float warp_absmax(float x, int width = 32) {
    return reduce<true>(fabsf(x), width);
}
__device__ __forceinline__ float warp_sum(float x, int width = 32) {
    return reduce<false>(x, width);
}

__device__ __forceinline__ void trap_pre_sm80() {
    if (!(blockIdx.x || blockIdx.y || threadIdx.x))
        printf("[svdquant_w4a4] int4 MMA requires sm_80 or newer.\n");
    __trap();
}

template<mma::Operand Kind>
__device__ __forceinline__ void dot_int4(const uint32_t* a, const uint32_t* b,
                                         const int32_t* initial, int32_t* out) {
#if __CUDA_ARCH__ >= 800
    mma::dot4<Kind, mma::MMAMode::kInplaceUpdate>(out, a, b, initial);
#else
#pragma unroll
    for (int i = 0; i < 4; ++i)
        out[i] = 0;
#endif
}

__device__ __forceinline__ void mma_m16n8k64_s4s4s32(
    const uint32_t* a, const uint32_t* b, const int32_t* initial, int32_t* out) {
    dot_int4<mma::Operand::s4>(a, b, initial, out);
}
__device__ __forceinline__ void mma_m16n8k64_u4s4s32(
    const uint32_t* a, const uint32_t* b, const int32_t* initial, int32_t* out) {
    dot_int4<mma::Operand::u4>(a, b, initial, out);
}

__device__ __forceinline__ uint32_t cvta_smem_u32(const void* ptr) {
#if __CUDA_ARCH__ >= 800
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
#else
    return 0;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&out)[4], uint32_t address) {
#if __CUDA_ARCH__ >= 800
    mma::load_matrix<4>(out, address);
#else
#pragma unroll
    for (auto& value : out)
        value = 0;
#endif
}

template<class T>
__device__ __forceinline__ void mma_m16n8k16_f32(
    float (&acc)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if __CUDA_ARCH__ >= 800
    static_assert(std::is_same_v<T, half> || std::is_same_v<T, nv_bfloat16>);
    constexpr auto kind = std::is_same_v<T, half> ? mma::Operand::f16 : mma::Operand::bf16;
    mma::dot4<kind, mma::MMAMode::kInplaceUpdate>(acc, a, b);
#endif
}

__device__ __forceinline__ void cp_async_16b(void* dst, const void* src) {
    cp_async::load_128b<cp_async::PrefetchMode::kNoPrefetch>(
        static_cast<uint4*>(dst), static_cast<const uint4*>(src));
}
__device__ __forceinline__ void cp_async_commit_group() { cp_async::commit_group(); }
template<int N> __device__ __forceinline__ void cp_async_wait_group() { cp_async::wait_group<N>(); }
}
