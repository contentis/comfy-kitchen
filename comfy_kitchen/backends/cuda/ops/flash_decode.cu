// SPDX-License-Identifier: BSD-3-Clause
#include "utils.cuh"
#include <cmath>
#ifndef M_LOG2E
#define M_LOG2E 1.4426950408889634074
#endif

namespace comfy::flash_decode {
struct DecodeStrides {
    int64_t batch, row, head;
    __device__ int64_t offset(int b, int r, int h) const { return b * batch + r * row + h * head; }
};

using BF = __nv_bfloat16;
struct alignas(16) Values {
    __nv_bfloat162 pairs[4];
};
__device__ Values load(const BF* data, int64_t base, int lane) {
    return reinterpret_cast<const Values*>(data + base)[lane];
}

__global__ void tree_merge_attention(const BF* out, const float* lse, const BF* q, const BF* k, const BF* v,
                      const int* mask, BF* dest, int batches, int rows, int heads, int ratio,
                      DecodeStrides qo, DecodeStrides ko, DecodeStrides vo, DecodeStrides oo,
                      DecodeStrides dest_o) {
    int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x % 32, h = warp % heads, r = warp / heads % rows;
    int b = warp / heads / rows;
    if (b >= batches)
        return;
    auto query = load(q, qo.offset(b, r, h), lane);
    auto acc = load(out, oo.offset(b, r, h), lane);
    float maximum = lse[(b * heads + h) * rows + r];
    float logits[8];
    int row_mask = mask[r] & ((1 << rows) - 1);
    for (int bits = row_mask; bits; bits &= bits - 1) {
        int t = __ffs(bits) - 1;
        auto key = load(k, ko.offset(b, t, h / ratio), lane);
        float dot = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 a = __bfloat1622float2(query.pairs[i]), c = __bfloat1622float2(key.pairs[i]);
            dot += a.x * c.x + a.y * c.y;
        }
#pragma unroll
        for (int bit = 16; bit; bit /= 2)
            dot += __shfl_xor_sync(~0u, dot, bit);
        logits[t] = dot * 0.0625f;
        maximum = fmaxf(maximum, logits[t]);
    }
    float total = expf(lse[(b * heads + h) * rows + r] - maximum);
    float2 accum[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        auto f = __bfloat1622float2(acc.pairs[i]);
        accum[i] = make_float2(f.x * total, f.y * total);
    }
    for (int bits = row_mask; bits; bits &= bits - 1) {
        int t = __ffs(bits) - 1;
        float weight = expf(logits[t] - maximum);
        auto value = load(v, vo.offset(b, t, h / ratio), lane);
        total += weight;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            auto f = __bfloat1622float2(value.pairs[i]);
            accum[i].x = fmaf(f.x, weight, accum[i].x);
            accum[i].y = fmaf(f.y, weight, accum[i].y);
        }
    }
    float inverse = 1.f / total;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        acc.pairs[i] = __floats2bfloat162_rn(accum[i].x * inverse, accum[i].y * inverse);
    reinterpret_cast<Values*>(dest + dest_o.offset(b, r, h))[lane] = acc;
}
}

extern "C" void launch_flash_decode_tree_merge(
    const void* out, const float* lse, const void* q, const void* k, const void* v, const int* mask, void* dest,
    int b, int rows, int heads, int kv_heads, int64_t qb, int64_t qh, int64_t qr,
    int64_t kb, int64_t kh, int64_t kr, int64_t vb, int64_t vh, int64_t vr,
    int64_t ob, int64_t orow, int64_t db, int64_t dr, cudaStream_t stream) {
    using comfy::flash_decode::BF;
    comfy::flash_decode::tree_merge_attention<<<(b * rows * heads + 7) / 8, 256, 0, stream>>>(
        static_cast<const BF*>(out), lse, static_cast<const BF*>(q), static_cast<const BF*>(k),
        static_cast<const BF*>(v), mask, static_cast<BF*>(dest), b, rows, heads, heads / kv_heads,
        {qb, qr, qh}, {kb, kr, kh}, {vb, vr, vh}, {ob, orow, 256}, {db, dr, 256});
}

// Keep the tree merge independent of FlashAttention's implementation headers.
#include "flash.h"
#include "flash_fwd_kernel.h"

namespace flash {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define DECODE_PARAM __grid_constant__
#else
#define DECODE_PARAM
#endif
namespace {
template<int D>
using DecodeTile = Flash_fwd_kernel_traits<D, 64, 16384 / D, 4, false, false, cutlass::bfloat16_t>;

template<class Tile, bool Causal, bool Split>
__global__ void attend(DECODE_PARAM const Flash_fwd_params args) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    compute_attn_splitkv<Tile, Causal, false, false, false, true, false, Split, false>(args);
#endif
}

template<class Tile> constexpr int combine_rows = 512 / Tile::kHeadDim > 4 ? 8 : 4;

template<class Tile, int Bits>
__global__ void combine(DECODE_PARAM const Flash_fwd_params args) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    combine_attn_seqk_parallel<Tile, combine_rows<Tile>, Bits, true>(args);
#endif
}

template<int D, bool Causal>
void submit(const Flash_fwd_params& args, cudaStream_t stream) {
    using Tile = DecodeTile<D>;
    constexpr int memory = Tile::kSmemSize;
    bool split = args.num_splits > 1;
    auto run = split ? attend<Tile, Causal, true> : attend<Tile, Causal, false>;
    dim3 grid((args.seqlen_q + Tile::kBlockM - 1) / Tile::kBlockM,
              split ? args.num_splits : args.b, args.h * (split ? args.b : 1));
    CUDA_CHECK(cudaFuncSetAttribute(run, cudaFuncAttributeMaxDynamicSharedMemorySize, memory));
    run<<<grid, Tile::kNThreads, memory, stream>>>(args);
    if (split) {
        using Kernel = void (*)(Flash_fwd_params);
        constexpr Kernel kernels[]{combine<Tile, 1>, combine<Tile, 2>, combine<Tile, 3>,
                                   combine<Tile, 4>, combine<Tile, 5>};
        int index = 0;
        while (index < 4 && args.num_splits > (2 << index))
            ++index;
        int count = args.b * args.h * args.seqlen_q;
        kernels[index]<<<(count + combine_rows<Tile> - 1) / combine_rows<Tile>, Tile::kNThreads, 0, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
}
}
}

namespace {
using comfy::flash_decode::DecodeStrides;

void decode(const void* q, const void* k, const void* v, const int* lengths,
            void* out, float* lse, float* split_lse, float* split_out, int b, int rows, int heads,
            int groups, int width, int capacity, int splits, bool causal,
            DecodeStrides query, DecodeStrides cache, DecodeStrides output, cudaStream_t stream) {
    flash::Flash_fwd_params p{};
    p.q_ptr = const_cast<void*>(q);
    p.k_ptr = const_cast<void*>(k);
    p.v_ptr = const_cast<void*>(v);
    p.o_ptr = out;
    p.oaccum_ptr = split_out;
    p.softmax_lse_ptr = lse;
    p.softmax_lseaccum_ptr = split_lse;
    p.seqused_k = const_cast<int*>(lengths);
    p.q_batch_stride = query.batch;
    p.q_head_stride = query.head;
    p.q_row_stride = query.row;
    p.k_batch_stride = p.v_batch_stride = cache.batch;
    p.k_head_stride = p.v_head_stride = cache.head;
    p.k_row_stride = p.v_row_stride = cache.row;
    p.o_batch_stride = output.batch;
    p.o_head_stride = output.head;
    p.o_row_stride = output.row;
    p.b = b;
    p.h = heads;
    p.h_k = groups;
    p.h_h_k_ratio = heads / groups;
    p.seqlen_q = rows;
    p.seqlen_q_rounded = (rows + 127) / 128 * 128;
    p.seqlen_k = capacity;
    p.total_q = b * rows;
    p.d_rounded = p.d = width;
    p.scale_softmax = 1.f / std::sqrt(float(width));
    p.scale_softmax_log2 = p.scale_softmax * float(M_LOG2E);
    p.window_size_left = -1;
    p.window_size_right = causal ? 0 : -1;
    p.num_splits = splits;
    p.is_bf16 = true;
    p.unpadded_lse = width == 64;
    if (width == 64)
        flash::submit<64, false>(p, stream);
    else if (width == 128)
        flash::submit<128, false>(p, stream);
    else if (causal)
        flash::submit<256, true>(p, stream);
    else
        flash::submit<256, false>(p, stream);
}
}

extern "C" void launch_flash_decode(
    const void* q, const void* k, const void* v, const int* lengths,
    void* out, float* lse, float* split_lse, float* split_out, int b, int rows, int heads, int width,
    int capacity, int splits, int64_t qb, int64_t qr, int64_t qh,
    int64_t kb, int64_t kr, int64_t kh, cudaStream_t stream) {
    DecodeStrides query{qb, qr, qh};
    decode(q, k, v, lengths, out, lse, split_lse, split_out, b, rows, heads, heads, width, capacity,
           splits, false, query, {kb, kr, kh}, query, stream);
}

extern "C" void launch_flash_decode_gqa(
    const void* q, const void* k, const void* v, const int* lengths,
    void* out, float* lse, float* split_lse, float* split_out, int b, int rows, int heads, int kv_heads,
    int capacity, int splits, bool causal, int64_t qb, int64_t qr, int64_t qh,
    int64_t kb, int64_t kr, int64_t kh, int64_t ob, int64_t orow, int64_t oh, cudaStream_t stream) {
    decode(q, k, v, lengths, out, lse, split_lse, split_out, b, rows, heads, kv_heads, 256, capacity,
           splits, causal, {qb, qr, qh}, {kb, kr, kh}, {ob, orow, oh}, stream);
}
