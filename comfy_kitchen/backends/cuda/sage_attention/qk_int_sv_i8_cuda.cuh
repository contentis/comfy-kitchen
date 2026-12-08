// SPDX-FileCopyrightText: Copyright (c) 2024 by SageAttention team.
// SPDX-FileContributor: NVIDIA CORPORATION & AFFILIATES, 2025.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attn_utils.cuh"

namespace comfy::sage {
template<QuantGranularity Gran, unsigned CTA, unsigned WarpRows, unsigned Threads, unsigned Block>
__device__ __forceinline__ unsigned scale_index(
    unsigned head, unsigned extent, unsigned tile, unsigned warp_index, unsigned thread_index) {
    if constexpr (Gran == QuantGranularity::kPerBlock)
        return head * div_ceil(extent, CTA) + tile;
    if constexpr (Gran == QuantGranularity::kPerWarp)
        return (head * div_ceil(extent, CTA) + tile) * (CTA / WarpRows) + warp_index;
    const unsigned groups_per_head = div_ceil(extent, Block) * (Block / WarpRows);
    return (head * groups_per_head + (tile * CTA) / WarpRows + warp_index) * Threads + thread_index;
}

template<class T, int CTA, int WarpRows, int Dim, bool Scale, bool Center, bool LSE, bool Custom>
__device__ __forceinline__ void write_attention(
    int8_t* scratch, T* output, float* lse, const float* scale, const float* mean,
    const float (&acc)[WarpRows / 16][Dim / 16][8], const RowState (&stats)[WarpRows / 16][2],
    unsigned warp_q, unsigned row_base, unsigned valid_rows, unsigned stride) {
    constexpr unsigned cols = Dim / 16;
    constexpr unsigned groups = WarpRows / 16;
    const unsigned lane = threadIdx.x;
    const unsigned row = warp_q * WarpRows + lane / 4;
    const unsigned col = (lane % 4) * 2;
    Tile<Dim * sizeof(T)> out_tile(scratch);

#pragma unroll
    for (unsigned r = 0; r < groups; ++r) {
        float inv[2];
        bool keep[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            auto sum = stats[r][i].denominator;
            sum += math::shfl_xor_sync(sum, 1);
            sum += math::shfl_xor_sync(sum, 2);
            inv[i] = math::ptx_rcp(sum);
            if constexpr (Custom) {
                unsigned active = stats[r][i].valid;
                active |= math::shfl_xor_sync(active, 1);
                active |= math::shfl_xor_sync(active, 2);
                keep[i] = active;
            }
            if constexpr (LSE) {
                const auto q = row_base + row + r * 16 + i * 8;
                if (lane % 4 == 0 && q < valid_rows)
                    lse[q] = stats[r][i].maximum + math::ptx_log2(sum);
            }
        }
#pragma unroll
        for (unsigned c = 0; c < cols; ++c) {
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                unsigned which = row_group(i), d = c * 16 + col + fragment_col(i);
                float left = acc[r][c][i] * inv[which];
                float right = acc[r][c][i + 1] * inv[which];
                if constexpr (Custom) {
                    if (!keep[which])
                        left = right = 0.f;
                }
                if constexpr (Scale) {
                    left *= scale[d];
                    right *= scale[d + 1];
                }
                if constexpr (Center) {
                    left += mean[d];
                    right += mean[d + 1];
                }
                const auto offset = out_tile.get_permuted_offset(row + r * 16 + 8 * which, d / 8);
                T* ptr = reinterpret_cast<T*>(out_tile.base + offset) + (d & 7);
                if constexpr (std::is_same_v<T, __half>)
                    *reinterpret_cast<__half2*>(ptr) = __floats2half2_rn(left, right);
                else
                    *reinterpret_cast<__nv_bfloat162*>(ptr) = __floats2bfloat162_rn(left, right);
            }
        }
    }

    __syncthreads();
    constexpr unsigned packs = Dim / 8;
    const unsigned tid = threadIdx.y * warp + lane;
    const unsigned workers = blockDim.y * warp;
    for (unsigned i = tid; i < CTA * packs; i += workers) {
        const unsigned q = row_base + i / packs;
        const unsigned d = i % packs;
        if (q < valid_rows)
            out_tile.store_128b(out_tile.get_permuted_offset(i / packs, d), output + q * stride + d * 8);
    }
}
}

template<bool SkipTiles, uint32_t CTA_Q, uint32_t CTA_K, uint32_t WARP_Q, uint32_t WARP_K,
         uint32_t Dim, DataType QK, QuantGranularity QGran, QuantGranularity KGran,
         class Accum = float, bool Buffer = false, class Output = half, ComputeUnit Denominator,
         MaskMode Mode = MaskMode::kNone, bool LSE = false, bool ScaleV = false, bool MeanV = false,
         bool HalfAccum = false, bool Fuse = true, bool SkipCopies = false,
         class Offset = uint32_t, bool Decode = false>
__device__ __forceinline__ void qk_int_sv_i8_attn_body(
    int8_t* q, int8_t* k, int8_t* v, Output* output, float* lse,
    float* qs, float* ks, float* vs, float* vm, const void* mask_data,
    int64_t mask_b, int64_t mask_h, int64_t mask_q, int64_t mask_k, int mask_dtype,
    uint32_t q_rows, uint32_t k_rows, uint32_t kv_groups,
    Offset q_batch, uint32_t q_stride, Offset q_head,
    Offset k_batch, uint32_t k_stride, Offset k_head,
    Offset v_batch, Offset v_head, uint32_t v_stride,
    Offset o_batch, uint32_t o_stride, Offset o_head, float softmax_scale, const float* bias_data) {
    using namespace comfy::sage;
    static_assert(QK == DataType::kInt8 || QK == DataType::kInt4);
    static_assert(QGran != QuantGranularity::kPerTensor && KGran != QuantGranularity::kPerTensor);
    static_assert(std::is_same_v<Accum, float> && Denominator == ComputeUnit::kCudaCore);
    static_assert(Dim % 64 == 0 && Dim <= 256 && CTA_K % 64 == 0 && CTA_K <= 128);
    constexpr bool int4 = QK == DataType::kInt4;
    constexpr unsigned qk_bytes = int4 ? Dim / 2 : Dim;
    constexpr unsigned q_tiles = WARP_Q / 16, k_tiles = WARP_K / 16, v_tiles = Dim / 16;
    constexpr unsigned k_warps = CTA_K / WARP_K, warps = (CTA_Q / WARP_Q) * k_warps;
    constexpr bool prepared = Mode == MaskMode::kPreparedKey;
    constexpr bool custom = Mode == MaskMode::kCustom || Mode == MaskMode::kCustomKey;
#if __CUDA_ARCH__ == 890
    constexpr bool cache_all = Dim == 128 && CTA_Q == 128 && CTA_K == 128 && Mode == MaskMode::kNone;
#else
    constexpr bool cache_all = false;
#endif
    constexpr bool cache_q = cache_all || qk_bytes == 32;
#if __CUDA_ARCH__ >= 1000
    constexpr bool fuse_unmasked = Fuse && Mode == MaskMode::kNone;
#else
    constexpr bool fuse_unmasked = Mode == MaskMode::kNone;
#endif

    extern __shared__ __align__(16) int8_t workspace[];
    const unsigned b = Decode ? 0 : blockIdx.z, q_block = Decode ? 0 : blockIdx.x;
    const unsigned h = blockIdx.y, kh = h / kv_groups;
    const unsigned qh = b * gridDim.y + h, kvh = b * (gridDim.y / kv_groups) + kh;
    const unsigned warp_q = threadIdx.y / k_warps, warp_k = threadIdx.y % k_warps;
    const unsigned lane = threadIdx.x;
    const unsigned q_base = q_block * CTA_Q, q_warp = warp_q * WARP_Q;
    const unsigned k_warp = warp_k * WARP_K;
    const unsigned row_lane = lane / 4, col_lane = (lane % 4) * 2;
    constexpr unsigned packed_q_warp = Dim == 256 ? 16 : 32;
    unsigned qsi;
    if constexpr (QGran == QuantGranularity::kPerThread && (prepared || CTA_Q == 64)) {
        qsi = scale_index<QGran, CTA_Q, packed_q_warp, 8, 128>(
            qh, q_rows, q_block, q_warp / packed_q_warp, row_lane);
    } else {
        constexpr unsigned width = QGran == QuantGranularity::kPerThread && Dim == 128 && WARP_Q == 16
            ? 32 : WARP_Q;
        qsi = scale_index<QGran, CTA_Q, width, 8, CTA_Q>(
            qh, q_rows, q_block, q_warp / width, row_lane);
    }
    const float q_scale = qs[qsi];
    const unsigned k_end = Mode == MaskMode::kCausal ? min(k_rows, q_base + CTA_Q) : k_rows;
    const unsigned tile_count = div_ceil(k_end, CTA_K);
    const unsigned stored_keys = Decode ? k_head / Dim : k_rows;
    const Mask<Mode> mask{mask_data, bias_data, b * mask_b + h * mask_h, mask_q, mask_k, mask_dtype};
    const auto* q_origin = q + b * q_batch + h * q_head;
    const auto* k_origin = k + b * k_batch + kh * k_head;
    const auto* v_origin = v + b * v_batch + kh * v_head;
    auto* out = output + b * o_batch + h * o_head;
    const float exponent_scale = softmax_scale * math::log2e;

    Tile<qk_bytes> q_tile(workspace);
    auto key_tile = [&](unsigned slot) {
        return Tile<qk_bytes>(workspace + qk_bytes * (cache_all ? slot * CTA_K : CTA_Q));
    };
    constexpr unsigned value_start = cache_all ? 2 * CTA_K : CTA_Q + CTA_K;
    Tile<CTA_K> v_tile(workspace + value_start * qk_bytes);

    auto tile_bias = [&](unsigned tile) {
        if constexpr (prepared)
            return mask.tile_bias[mask.head_offset + tile * CTA_K / 128];
        return 0.f;
    };
    auto next_active = [&](unsigned start) {
        if constexpr (prepared && Dim == 128) {
            while (start < tile_count && tile_bias(start) == -CUDART_INF_F)
                ++start;
        }
        return start;
    };
    auto fetch_key = [&](unsigned tile, unsigned slot) {
        const unsigned start = tile * CTA_K;
        auto src = k_origin + start * k_stride;
        if (start + CTA_K <= k_rows)
            fetch_tile<CTA_K, qk_bytes, warps, false>(key_tile(slot), src, k_stride);
        else
            fetch_tile<CTA_K, qk_bytes, warps, true>(key_tile(slot), src, k_stride, k_rows - start);
    };

    fetch_tile<CTA_Q, qk_bytes, warps, true>(q_tile, q_origin + q_base * q_stride,
                                             q_stride, q_rows - q_base);
    unsigned current = next_active(0), slot = 0;
    if constexpr (!cache_all) {
        if (current < tile_count)
            fetch_key(current, slot);
    }
    cp_async::commit_group();
    cp_async::wait_group<0>();
    __syncthreads();

    uint32_t query_cache[cache_q ? qk_bytes / 32 : 1][q_tiles][4];
    if constexpr (cache_q) {
#pragma unroll
        for (unsigned i = 0; i < qk_bytes / 32; ++i) {
#pragma unroll
            for (unsigned r = 0; r < q_tiles; ++r)
                query_fragment<qk_bytes>(q_tile, query_cache[i][r], q_warp + r * 16, i);
        }
    }

    if constexpr (cache_all) {
        __syncthreads();
        if (current < tile_count)
            fetch_key(current, slot);
        cp_async::commit_group();
        cp_async::wait_group<0>();
        __syncthreads();
    }

    float accum[q_tiles][v_tiles][8]{};
    RowState states[q_tiles][2];
#pragma unroll
    for (auto& pair : states) {
        pair[0] = pair[1] = RowState{masked_score, 1.f, false};
    }
    for (; current < tile_count; slot ^= 1) {
        const unsigned next = next_active(current + 1);
        const unsigned key_start = current * CTA_K;
        const float k_scale = ks[scale_index<KGran, CTA_K, WARP_K, 4, CTA_K>(
            kvh, stored_keys, current, warp_k, lane % 4)];
        const float scale = exponent_scale * (q_scale * k_scale);
        const bool last = current + 1 == tile_count;

        fetch_tile<Dim, CTA_K, warps, false>(v_tile, v_origin + key_start, v_stride);
        if constexpr (cache_all) {
            if (next < tile_count)
                fetch_key(next, slot ^ 1);
        }
        cp_async::commit_group();

        int32_t dots[q_tiles][k_tiles][8];
        score_tiles<cache_q, int4, qk_bytes>(q_tile, key_tile(slot), dots, query_cache, q_warp, k_warp);
        uint32_t probs[q_tiles][k_tiles / 2][4];
        float weights[q_tiles][2];
#pragma unroll
        for (unsigned r = 0; r < q_tiles; ++r) {
            unsigned query = q_base + q_warp + r * 16 + row_lane;
            unsigned key = key_start + k_warp + col_lane;
            if constexpr (prepared && Dim == 128) {
                const float bias = tile_bias(current);
                if (!last && isfinite(bias)) {
                    probabilities<Mode, false, true>(dots[r], accum[r], states[r], probs[r],
                        weights[r], mask, query, key, q_rows, k_rows, scale, bias * math::log2e);
                    continue;
                }
            }
            if constexpr (fuse_unmasked) {
                if (!last) {
                    probabilities<Mode, true, false>(dots[r], accum[r], states[r], probs[r],
                        weights[r], mask, query, key, q_rows, k_rows, scale, 0.f);
                    continue;
                }
            }
            probabilities<Mode, false, false>(dots[r], accum[r], states[r], probs[r],
                weights[r], mask, query, key, q_rows, k_rows, scale, 0.f);
        }

        cp_async::wait_group<0>();
        __syncthreads();
        if constexpr (!cache_all) {
            if (next < tile_count)
                fetch_key(next, slot ^ 1);
            cp_async::commit_group();
        }
#if __CUDA_ARCH__ == 890
        if constexpr (Mode == MaskMode::kNone && warps == 4 && k_warps == 1 &&
                      q_tiles == 1 && v_tiles == 8 && k_tiles == 8)
            weighted_values_narrow<CTA_K>(v_tile, probs[0], weights[0], accum[0]);
        else
#endif
            weighted_values<CTA_K>(v_tile, probs, weights, accum, k_warp);
        if constexpr (!cache_all)
            cp_async::wait_group<0>();
        __syncthreads();
        current = next;
    }

    write_attention<Output, CTA_Q, WARP_Q, Dim, ScaleV, MeanV, LSE, custom>(
        workspace, out, LSE ? lse + qh * q_rows : nullptr,
        ScaleV ? vs + kvh * Dim : nullptr, MeanV ? vm + kvh * Dim : nullptr,
        accum, states, warp_q, q_base, q_rows, o_stride);
}

template<uint32_t CTA_Q, uint32_t CTA_K, uint32_t WARP_Q, uint32_t WARP_K, uint32_t Dim,
         DataType QK, QuantGranularity QGran, QuantGranularity KGran, class Accum = float,
         bool Buffer = false, class Output = half, ComputeUnit Denominator,
         MaskMode Mode = MaskMode::kNone, bool LSE = false, bool ScaleV = false, bool MeanV = false,
         bool HalfAccum = false, bool Fuse = true, class Offset = uint32_t>
__global__ void qk_int_sv_i8_attn_kernel(
    int8_t* q, int8_t* k, int8_t* v, Output* output, float* lse,
    float* qs, float* ks, float* vs, float* vm, const void* mask,
    int64_t mask_b, int64_t mask_h, int64_t mask_q, int64_t mask_k, int dtype,
    uint32_t q_rows, uint32_t k_rows, uint32_t groups,
    Offset q_batch, uint32_t q_stride, Offset q_head,
    Offset k_batch, uint32_t k_stride, Offset k_head,
    Offset v_batch, Offset v_head, uint32_t v_stride,
    Offset o_batch, uint32_t o_stride, Offset o_head, float softmax_scale, const float* bias) {
    qk_int_sv_i8_attn_body<true, CTA_Q, CTA_K, WARP_Q, WARP_K, Dim, QK, QGran, KGran,
        Accum, Buffer, Output, Denominator, Mode, LSE, ScaleV, MeanV, HalfAccum, Fuse, true, Offset>(
        q, k, v, output, lse, qs, ks, vs, vm, mask,
        mask_b, mask_h, mask_q, mask_k, dtype, q_rows, k_rows, groups, q_batch, q_stride,
        q_head, k_batch, k_stride, k_head, v_batch, v_head, v_stride,
        o_batch, o_stride, o_head, softmax_scale, bias);
}
