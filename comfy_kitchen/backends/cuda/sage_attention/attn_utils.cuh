// SPDX-FileCopyrightText: Copyright (c) 2024 by SageAttention team.
// SPDX-FileContributor: NVIDIA CORPORATION & AFFILIATES, 2025.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "math.cuh"
#include "permuted_smem.cuh"
#include <math_constants.h>
#include <climits>

template<class A, class B>
__host__ __device__ constexpr auto div_ceil(A value, B divisor) {
    return (value + divisor - 1) / divisor;
}

enum class MaskMode { kNone, kCausal, kCustom, kCustomKey, kPreparedKey };
enum class DataType { kHalf, kInt8, kInt4, kE4M3, kE5M2 };
enum class QuantGranularity { kPerTensor, kPerBlock, kPerWarp, kPerThread };
enum class ComputeUnit { kTensorCore, kCudaCore };

namespace comfy::sage {
constexpr unsigned warp = 32;
constexpr float masked_score = -50000.f;
constexpr float probability_shift = 7.9943534f; // log2(255)

template<int Bytes>
using Tile = smem_t<Bytes == 32 ? SwizzleMode::k32B :
                    Bytes == 64 ? SwizzleMode::k64B : SwizzleMode::k128B, Bytes / 16>;

template<int Rows, int RowBytes, int Warps, bool Bounded>
__device__ __forceinline__ void fetch_tile(
    const Tile<RowBytes>& tile, const int8_t* src, uint32_t step, uint32_t live = Rows) {
    constexpr unsigned packs = RowBytes / 16;
    constexpr unsigned threads = Warps * warp;
    const unsigned tid = warp * threadIdx.y + threadIdx.x;
#pragma unroll
    for (unsigned i = tid; i < Rows * packs; i += threads) {
        const unsigned row = i / packs, col = i % packs;
        const auto offset = tile.get_permuted_offset(row, col);
        if constexpr (Bounded) {
            const bool active = row < live;
            const auto* address = active ? src + row * step + col * 16 : src;
            tile.template load_128b_async<cp_async::SharedMemFillMode::kFillZero>(
                offset, address, active);
        } else {
            tile.load_128b_async(offset, src + row * step + col * 16);
        }
    }
}

template<int Width>
__device__ __forceinline__ void query_fragment(
    const Tile<Width>& q, uint32_t (&a)[4], unsigned row, unsigned inner) {
    const unsigned lane = threadIdx.x;
    q.ldmatrix_m8n8x4(q.get_permuted_offset(row + (lane & 15), inner * 2 + lane / 16), a);
}

template<int Width>
__device__ __forceinline__ void key_fragment(
    const Tile<Width>& k, uint32_t (&b)[4], unsigned row, unsigned inner) {
    const unsigned lane = threadIdx.x;
    const unsigned r = (lane & 7) + ((lane & 16) >> 1);
    const unsigned c = (lane >> 3) & 1;
    k.ldmatrix_m8n8x4(k.get_permuted_offset(row + r, inner * 2 + c), b);
}

template<bool Cached, bool Int4, int Width, int Rows, int Cols>
__device__ __forceinline__ void score_tiles(
    const Tile<Width>& q, const Tile<Width>& k, int32_t (&result)[Rows][Cols][8],
    const uint32_t (&cache)[Cached ? Width / 32 : 1][Rows][4],
    unsigned row_base, unsigned key_base) {
    auto product = [&](auto mode, unsigned inner) {
        uint32_t query[Rows][4];
        if constexpr (!Cached) {
#pragma unroll
            for (int r = 0; r < Rows; ++r)
                query_fragment<Width>(q, query[r], row_base + r * 16, inner);
        }
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            uint32_t key[4];
            key_fragment<Width>(k, key, key_base + c * 16, inner);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const uint32_t* a = Cached ? cache[inner][r] : query[r];
                if constexpr (Int4)
                    mma::mma_sync_m16n16k64_row_col_s4s4s32<decltype(mode)::value>(result[r][c], a, key);
                else
                    mma::mma_sync_m16n16k32_row_col_s8s8s32<decltype(mode)::value>(result[r][c], a, key);
            }
        }
    };
    product(std::integral_constant<mma::MMAMode, mma::MMAMode::kInit>{}, 0);
#pragma unroll
    for (unsigned k_group = 1; k_group < Width / 32; ++k_group)
        product(std::integral_constant<mma::MMAMode, mma::MMAMode::kInplaceUpdate>{}, k_group);
}

__device__ __forceinline__ unsigned row_group(int element) {
    return (element >> 1) & 1;
}

__device__ __forceinline__ unsigned fragment_col(int element) {
    return (element >> 2) * 8 + (element & 1);
}

template<MaskMode Mode>
struct Mask {
    const void* data;
    const float* tile_bias;
    int64_t head_offset, query_stride, key_stride;
    int dtype;

    __device__ __forceinline__ float bias(unsigned q, unsigned k, bool& keep) const {
        if constexpr (Mode == MaskMode::kPreparedKey)
            return static_cast<const float*>(data)[head_offset + k];
        if constexpr (Mode == MaskMode::kCustom || Mode == MaskMode::kCustomKey) {
            if (keep) {
                auto i = head_offset + k * key_stride;
                if constexpr (Mode == MaskMode::kCustom)
                    i += q * query_stride;
                if (dtype == 3)
                    keep = static_cast<const uint8_t*>(data)[i] != 0;
                else {
                    const float x = dtype == 0 ? static_cast<const float*>(data)[i] :
                        dtype == 1 ? float(static_cast<const half*>(data)[i]) :
                                     float(static_cast<const nv_bfloat16*>(data)[i]);
                    keep = isfinite(x);
                    return x;
                }
            }
        }
        return 0.f;
    }
};

struct RowState {
    float maximum, denominator;
    bool valid;
};

template<MaskMode Mode, bool Fused, bool ConstantBias, int KCols, int VCols>
__device__ __forceinline__ void probabilities(
    int32_t (&dots)[KCols][8], float (&out)[VCols][8], RowState (&state)[2],
    uint32_t (&packed)[KCols / 2][4], float (&weight)[2], const Mask<Mode>& mask,
    unsigned q_base, unsigned k_base, unsigned q_len, unsigned k_len,
    float scale, float uniform_bias) {
    constexpr bool custom = Mode == MaskMode::kCustom || Mode == MaskMode::kCustomKey;
    constexpr bool prepared = Mode == MaskMode::kPreparedKey;
    constexpr bool scaled = custom || prepared;
    float scores[KCols][8];
    const float minimum = Fused ? -CUDART_INF_F : masked_score;
    float local_max[]{minimum, minimum};

#pragma unroll
    for (int col = 0; col < KCols; ++col) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned r = row_group(i), q = q_base + r * 8;
            const unsigned k = k_base + col * 16 + fragment_col(i);
            float score = math::i2f_exact(dots[col][i]);
            if constexpr (!ConstantBias) {
                bool keep = k < k_len;
                if constexpr (Mode == MaskMode::kCausal)
                    keep &= k <= q;
                if constexpr (Mode == MaskMode::kCustom)
                    keep &= q < q_len;
                if constexpr (scaled) {
                    const auto bias = mask.bias(q, k, keep);
                    if constexpr (prepared)
                        score = fmaf(score, scale, bias * math::log2e);
                    else
                        score = keep ? __fmul_rn(score, scale) + bias * math::log2e : masked_score;
                } else if constexpr (!Fused) {
                    if (!keep)
                        score = -1.e30f;
                }
                if constexpr (custom)
                    state[r].valid |= keep;
            }
            scores[col][i] = score;
            local_max[r] = fmaxf(local_max[r], score);
        }
    }

    float exponent_bias[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float tile_max;
        if constexpr (ConstantBias)
            tile_max = fmaf(local_max[r], scale, -probability_shift) + uniform_bias;
        else if constexpr (scaled)
            tile_max = local_max[r] - probability_shift;
        else
            tile_max = fmaf(local_max[r], scale, -probability_shift);
        tile_max = fmaxf(tile_max, math::shfl_xor_sync(tile_max, 1));
        tile_max = fmaxf(tile_max, math::shfl_xor_sync(tile_max, 2));
        auto& row = state[r];
        const float smaller = math::ptx_exp2(-fabsf(row.maximum - tile_max));
        const float old = row.maximum < tile_max ? smaller : 1.f;
        weight[r] = tile_max < row.maximum ? smaller : 1.f;
        row.maximum = fmaxf(row.maximum, tile_max);
        row.denominator *= old;
        exponent_bias[r] = (ConstantBias ? uniform_bias : 0.f) - tile_max;
#pragma unroll
        for (int col = 0; col < VCols; ++col) {
            out[col][r * 2] *= old;
            out[col][r * 2 + 1] *= old;
            out[col][r * 2 + 4] *= old;
            out[col][r * 2 + 5] *= old;
        }
    }

#pragma unroll
    for (int col = 0; col < KCols; ++col) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float* s = scores[col] + r * 2;
            auto p = [&](int i) {
                if constexpr (scaled && !ConstantBias)
                    return math::ptx_exp2(s[i] + exponent_bias[r]);
                else
                    return math::ptx_exp2(fmaf(s[i], scale, exponent_bias[r]));
            };
            const float a = p(0), b = p(1), c = p(4), d = p(5);
            const uint32_t word = Fused ? mma::pack_u8x4_exact_nonneg(a, b, c, d)
                                        : mma::pack_u8x4_exact(a, b, c, d);
            packed[col / 2][r + 2 * (col & 1)] = word;
            const float sum = prepared || Fused
                ? math::i2f_exact(int32_t(__dp4a(word, 0x01010101u, 0u)))
                : (a + b) + (c + d);
            state[r].denominator += sum * weight[r];
        }
    }
}

template<int VWidth, int Cols, int KGroups>
__device__ __forceinline__ void weighted_values_narrow(
    const Tile<VWidth>& values, const uint32_t (&p)[KGroups][4], const float (&weight)[2],
    float (&out)[Cols][8]) {
    const unsigned lane = threadIdx.x;
    const unsigned column = (lane / 8) & 1;
    auto multiply = [&](int slice, int32_t (&acc)[4]) {
        auto step = [&](auto mode, int k) {
            uint32_t fragment[2];
            values.ldmatrix_m8n8x2(values.get_permuted_offset(slice * 8 + (lane & 7), 2 * k + column),
                                    fragment);
            mma::mma_sync_m16n8k32_row_col_u8s8s32<decltype(mode)::value>(acc, p[k], fragment);
        };
        step(std::integral_constant<mma::MMAMode, mma::MMAMode::kInit>{}, 0);
#pragma unroll
        for (int k = 1; k < KGroups; ++k)
            step(std::integral_constant<mma::MMAMode, mma::MMAMode::kInplaceUpdate>{}, k);
    };
    auto update = [&](int slice, const int32_t (&acc)[4]) {
        auto* dst = out[slice / 2] + (slice & 1) * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            dst[i] = fmaf(math::i2f_exact(acc[i]), weight[i >> 1], dst[i]);
    };
    int32_t previous[4];
    multiply(0, previous);
#pragma unroll
    for (int i = 1; i < Cols * 2; i += 2) {
        int32_t current[4];
        multiply(i, current);
        update(i - 1, previous);
        if (i + 1 < Cols * 2)
            multiply(i + 1, previous);
        update(i, current);
    }
}

template<int VWidth, int Rows, int Cols, int KGroups>
__device__ __forceinline__ void weighted_values(
    const Tile<VWidth>& values, const uint32_t (&p)[Rows][KGroups][4],
    const float (&weight)[Rows][2], float (&out)[Rows][Cols][8], unsigned value_base) {
#pragma unroll
    for (int col = 0; col < Cols; ++col) {
        int32_t accum[Rows][8];
        auto product = [&](auto mode, int group) {
            uint32_t v[4];
            key_fragment<VWidth>(values, v, col * 16, value_base / 32 + group);
#pragma unroll
            for (int row = 0; row < Rows; ++row)
                mma::mma_sync_m16n16k32_row_col_u8s8s32<decltype(mode)::value>(accum[row], p[row][group], v);
        };
        product(std::integral_constant<mma::MMAMode, mma::MMAMode::kInit>{}, 0);
#pragma unroll
        for (int group = 1; group < KGroups; ++group)
            product(std::integral_constant<mma::MMAMode, mma::MMAMode::kInplaceUpdate>{}, group);
#pragma unroll
        for (int row = 0; row < Rows; ++row) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                out[row][col][i] = fmaf(math::i2f_exact(accum[row][i]), weight[row][row_group(i)], out[row][col][i]);
        }
    }
}
}
