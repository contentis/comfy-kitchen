// SPDX-FileCopyrightText: Copyright (c) 2023 by FlashInfer team.
// SPDX-FileCopyrightText: Copyright (c) 2024 by SageAttention team.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

namespace mma {
enum class MMAMode { kInit, kInplaceUpdate };
enum class Operand { s8, u8, s4, u4, f16, bf16, e4m3 };

template<unsigned Count, bool Transpose = false>
__device__ __forceinline__ void load_matrix(uint32_t* words, uint32_t shared) {
#if __CUDA_ARCH__ >= 750
    if constexpr (Count == 2) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                     : "=r"(words[0]), "=r"(words[1]) : "r"(shared));
    } else if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                     : "=r"(words[0]), "=r"(words[1]), "=r"(words[2]), "=r"(words[3]) : "r"(shared));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                     : "=r"(words[0]), "=r"(words[1]), "=r"(words[2]), "=r"(words[3]) : "r"(shared));
    }
#else
    __brkpt();
#endif
}

template<class T>
__device__ __forceinline__ void ldmatrix_m8n8x2(uint32_t* words, const T* ptr) {
    load_matrix<2>(words, __cvta_generic_to_shared(ptr));
}
template<class T>
__device__ __forceinline__ void ldmatrix_m8n8x4(uint32_t* words, const T* ptr) {
    load_matrix<4>(words, __cvta_generic_to_shared(ptr));
}
template<class T>
__device__ __forceinline__ void ldmatrix_m8n8x4_trans(uint32_t* words, const T* ptr) {
    load_matrix<4, true>(words, __cvta_generic_to_shared(ptr));
}

template<MMAMode Mode, Operand AType>
__device__ __forceinline__ void turing_dot(int32_t* acc, uint32_t a, uint32_t b) {
#if __CUDA_ARCH__ >= 750
    const int x = Mode == MMAMode::kInit ? 0 : acc[0];
    const int y = Mode == MMAMode::kInit ? 0 : acc[1];
#define COMFY_MMA_8(kind) \
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32." kind ".s8.s32 {%0,%1},{%2},{%3},{%4,%5};" \
                 : "=r"(acc[0]), "=r"(acc[1]) : "r"(a), "r"(b), "r"(x), "r"(y))
    if constexpr (AType == Operand::s8)
        COMFY_MMA_8("s8");
    else
        COMFY_MMA_8("u8");
#undef COMFY_MMA_8
#else
    __brkpt();
#endif
}

#define COMFY_MMA_4(mnemonic, reg) \
    asm volatile("mma.sync.aligned.m16n8" mnemonic " {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};" \
                 : "=" reg(acc[0]), "=" reg(acc[1]), "=" reg(acc[2]), "=" reg(acc[3]) \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), \
                   reg(prior(0)), reg(prior(1)), reg(prior(2)), reg(prior(3)))

template<Operand Kind, MMAMode Mode, class T>
__device__ __forceinline__ void dot4(T* acc, const uint32_t* a, const uint32_t* b,
                                     const T* initial = nullptr) {
    auto prior = [&](int i) -> T { return Mode == MMAMode::kInit ? T(0) : (initial ? initial : acc)[i]; };
    if constexpr (Kind == Operand::e4m3) {
#if CUDA_VERSION >= 12040 && __CUDA_ARCH__ >= 890
        COMFY_MMA_4("k32.row.col.f32.e4m3.e4m3.f32", "f");
#else
        __brkpt();
#endif
    } else if constexpr (Kind == Operand::s8 || Kind == Operand::u8) {
#if __CUDA_ARCH__ >= 800
        if constexpr (Kind == Operand::u8)
            COMFY_MMA_4("k32.row.col.s32.u8.s8.s32", "r");
        else
            COMFY_MMA_4("k32.row.col.s32.s8.s8.s32", "r");
#else
#pragma unroll
        for (int row = 0; row < 2; ++row) {
            turing_dot<Mode, Kind>(acc + 2 * row, a[row], b[0]);
            turing_dot<MMAMode::kInplaceUpdate, Kind>(acc + 2 * row, a[row + 2], b[1]);
        }
#endif
    } else {
#if __CUDA_ARCH__ >= 800
        if constexpr (Kind == Operand::f16)
            COMFY_MMA_4("k16.row.col.f32.f16.f16.f32", "f");
        else if constexpr (Kind == Operand::bf16)
            COMFY_MMA_4("k16.row.col.f32.bf16.bf16.f32", "f");
        else if constexpr (Kind == Operand::s4)
            COMFY_MMA_4("k64.row.col.s32.s4.s4.s32", "r");
        else
            COMFY_MMA_4("k64.row.col.s32.u4.s4.s32", "r");
#else
        __brkpt();
#endif
    }
}
#undef COMFY_MMA_4

template<Operand Kind, MMAMode Mode>
__device__ __forceinline__ void dot2(uint32_t* acc, const uint32_t* a, const uint32_t* b) {
    const auto i = Mode == MMAMode::kInit ? 0u : acc[0];
    const auto j = Mode == MMAMode::kInit ? 0u : acc[1];
#define COMFY_MMA_2(mnemonic) \
    asm volatile("mma.sync.aligned.m16n8" mnemonic " {%0,%1},{%2,%3,%4,%5},{%6,%7},{%8,%9};" \
                 : "=r"(acc[0]), "=r"(acc[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), \
                   "r"(b[0]), "r"(b[1]), "r"(i), "r"(j))
    if constexpr (Kind == Operand::f16) {
#if __CUDA_ARCH__ >= 800
        COMFY_MMA_2("k16.row.col.f16.f16.f16.f16");
#else
        __brkpt();
#endif
    } else {
#if CUDA_VERSION >= 12080 && __CUDA_ARCH__ >= 890
        COMFY_MMA_2("k32.row.col.f16.e4m3.e4m3.f16");
#else
        __brkpt();
#endif
    }
#undef COMFY_MMA_2
}

#define COMFY_MMA_N16(name, kind, accum, count) \
    template<MMAMode Mode = MMAMode::kInplaceUpdate> \
    __device__ __forceinline__ void name(accum* c, const uint32_t* a, const uint32_t* b) { \
        dot##count<Operand::kind, Mode>(c, a, b); \
        dot##count<Operand::kind, Mode>(c + count, a, b + 2); \
    }
COMFY_MMA_N16(mma_sync_m16n16k16_row_col_f16f16f16, f16, uint32_t, 2)
COMFY_MMA_N16(mma_sync_m16n16k16_row_col_f16f16f32, f16, float, 4)
COMFY_MMA_N16(mma_sync_m16n16k32_row_col_f8f8f16, e4m3, uint32_t, 2)
COMFY_MMA_N16(mma_sync_m16n16k32_row_col_f8f8f32, e4m3, float, 4)
COMFY_MMA_N16(mma_sync_m16n16k32_row_col_s8s8s32, s8, int32_t, 4)
COMFY_MMA_N16(mma_sync_m16n16k32_row_col_u8s8s32, u8, int32_t, 4)
COMFY_MMA_N16(mma_sync_m16n16k64_row_col_s4s4s32, s4, int32_t, 4)
#undef COMFY_MMA_N16

template<MMAMode Mode = MMAMode::kInplaceUpdate>
__device__ __forceinline__ void mma_sync_m16n8k32_row_col_u8s8s32(
    int32_t* c, const uint32_t* a, const uint32_t* b) {
    dot4<Operand::u8, Mode>(c, a, b);
}

template<bool Nonnegative>
__device__ __forceinline__ uint32_t pack_impl(float a, float b, float c, float d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    auto round_byte = [](float x) {
        if constexpr (!Nonnegative)
            x = fmaxf(x, 0.f);
        return __float_as_uint(__fadd_rn(0x1p23f, fminf(255.f, x)));
    };
    return __byte_perm(__byte_perm(round_byte(a), round_byte(b), 0x40),
                       __byte_perm(round_byte(c), round_byte(d), 0x40), 0x5410);
#else
    const int x = __float2int_rn(a), y = __float2int_rn(b);
    const int z = __float2int_rn(c), w = __float2int_rn(d);
    uint32_t result, high;
    asm("cvt.pack.sat.u8.s32.b32 %0,%1,%2,0;" : "=r"(high) : "r"(w), "r"(z));
    asm("cvt.pack.sat.u8.s32.b32 %0,%1,%2,%3;"
        : "=r"(result) : "r"(y), "r"(x), "r"(high));
    return result;
#endif
}

__device__ __forceinline__ uint32_t pack_u8x4_exact(float a, float b, float c, float d) {
    return pack_impl<false>(a, b, c, d);
}
__device__ __forceinline__ uint32_t pack_u8x4_exact_nonneg(float a, float b, float c, float d) {
    return pack_impl<true>(a, b, c, d);
}

template<Operand Kind, uint32_t PackedOne>
__device__ __forceinline__ void rowsum(float* sums, uint32_t* scores) {
    const uint32_t ones[]{PackedOne, PackedOne};
    float acc[]{sums[0], 0.f, sums[1], 0.f};
    dot4<Kind, MMAMode::kInplaceUpdate>(acc, scores, ones);
    sums[0] = acc[0];
    sums[1] = acc[2];
}

__device__ __forceinline__ void rowsum_f8f8f32(float* sums, uint32_t* scores) {
    rowsum<Operand::e4m3, 0x38383838>(sums, scores);
}
__device__ __forceinline__ void rowsum_f16f16f32(float* sums, uint32_t* scores) {
    rowsum<Operand::f16, 0x3c003c00>(sums, scores);
}
}
