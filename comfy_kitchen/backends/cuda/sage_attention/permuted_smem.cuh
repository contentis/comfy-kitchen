// SPDX-FileCopyrightText: Copyright (c) 2023 by FlashInfer team.
// SPDX-FileCopyrightText: Copyright (c) 2024 by SageAttention team.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cp_async.cuh"
#include "mma.cuh"

enum class SwizzleMode { k32B, k64B, k128B };
using b128_t = uint4;

template<SwizzleMode Mode, uint32_t Stride>
struct smem_t {
    b128_t* base{};

    __device__ smem_t() {}
    template<class T> __device__ explicit smem_t(T* ptr) { set_base(ptr); }
    template<class T> __device__ void set_base(T* ptr) { base = reinterpret_cast<b128_t*>(ptr); }

    static __device__ __forceinline__ uint32_t phase(uint32_t row) {
        if constexpr (Mode == SwizzleMode::k128B)
            return row & 7;
        if constexpr (Mode == SwizzleMode::k64B)
            return (row >> 1) & 3;
        return 0;
    }

    // Strides and columns count 16-byte vectors.
    static __device__ __forceinline__ uint32_t get_permuted_offset(uint32_t row, uint32_t col) {
        return row * Stride + (col ^ phase(row));
    }

    template<unsigned Step>
    static __device__ __forceinline__ uint32_t advance_offset_by_row(uint32_t offset) {
        const uint32_t row = offset / Stride;
        return (offset ^ phase(row) ^ phase(row + Step)) + Step * Stride;
    }

    template<unsigned Step>
    static __device__ __forceinline__ uint32_t advance_offset_by_column(uint32_t offset) {
        return offset + Step;
    }

    template<unsigned Step>
    static __device__ __forceinline__ uint32_t advance_offset_by_column(uint32_t offset, uint32_t step) {
        constexpr unsigned span = Mode == SwizzleMode::k128B ? 8 : Mode == SwizzleMode::k64B ? 4 : 1;
        if constexpr (Step % span == 0)
            return offset + Step;
        const auto col = step * Step;
        const unsigned change = (col ^ (col + Step)) & (span - 1);
        return (offset ^ change) + (((col & (span - 1)) + Step) & ~(span - 1));
    }

    __device__ __forceinline__ void ldmatrix_m8n8x2(uint32_t offset, uint32_t* reg) const {
        mma::ldmatrix_m8n8x2(reg, base + offset);
    }
    __device__ __forceinline__ void ldmatrix_m8n8x4(uint32_t offset, uint32_t* reg) const {
        mma::ldmatrix_m8n8x4(reg, base + offset);
    }
    __device__ __forceinline__ void ldmatrix_m8n8x4_trans(uint32_t offset, uint32_t* reg) const {
        mma::ldmatrix_m8n8x4_trans(reg, base + offset);
    }

    template<cp_async::SharedMemFillMode Fill, class T>
    __device__ __forceinline__ void load_128b_async(uint32_t offset, const T* data, bool active) const {
        cp_async::pred_load_128b<cp_async::PrefetchMode::kPrefetch, Fill>(
            base + offset, reinterpret_cast<const b128_t*>(data), active);
    }
    template<class T>
    __device__ __forceinline__ void load_128b_async(uint32_t offset, const T* data) const {
        load_128b_async<cp_async::SharedMemFillMode::kNoFill>(offset, data, true);
    }
    template<class T>
    __device__ __forceinline__ void store_128b(uint32_t offset, T* data) const {
        *reinterpret_cast<b128_t*>(data) = base[offset];
    }
};
