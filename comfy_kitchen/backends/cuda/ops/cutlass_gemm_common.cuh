// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include "cutlass/cutlass.h"
#include "cutlass/gemm_coord.h"
#include "cutlass/gemm/gemm_enumerated_types.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"

namespace comfy_cutlass {
template<cudaDeviceAttr Attribute>
inline int cached_device_attribute(int fallback) {
    static std::atomic<int> cache[64]{};
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || unsigned(device) >= 64)
        return fallback;
    int value = cache[device].load(std::memory_order_relaxed);
    if (value)
        return value;
    cudaDeviceGetAttribute(&value, Attribute, device);
    value = value > 0 ? value : fallback;
    cache[device].store(value, std::memory_order_relaxed);
    return value;
}

inline int device_sm_count() {
    return cached_device_attribute<cudaDevAttrMultiProcessorCount>(1);
}
inline int device_l2_bytes() {
    return cached_device_attribute<cudaDevAttrL2CacheSize>(1 << 30);
}
constexpr int kBandRetainL2Bytes = 16 << 20;
using cutlass::gemm::GemmCoord;
using cutlass::gemm::GemmUniversalMode;

inline int stream_k_band_tiles(int retained, int sms, GemmCoord tile) {
    if (device_l2_bytes() >= kBandRetainL2Bytes)
        return retained;
    return std::max(1, int(std::lround(std::sqrt(double(sms) * tile.m() / tile.n()))));
}

template<int BandN = 0>
struct ThreadblockSwizzleLeanStreamKT {
    using StreamkFeature = void;
    template<class> struct KernelTraits {};
    enum ReductionStrategy { kNone, kAtomic, kMixed };
    static constexpr ReductionStrategy kReductionStrategy = kAtomic;

    GemmCoord problem_size, tiled_shape_;
    int iterations_per_tile{};
    int sk_blocks{}, sk_iterations{}, avail_sms{}, dp_blocks{};
    int dp_first_wave_tiles = 1;
    int reduction_blocks{};
    int sk_tiles{}, sk_waves{};
    bool cohort_raster = false;
    int band_tiles = BandN;

    ThreadblockSwizzleLeanStreamKT() = default;

    ThreadblockSwizzleLeanStreamKT(
        GemmUniversalMode, GemmCoord problem, GemmCoord tile, int, int,
        int sms, int requested, size_t, size_t, size_t, int)
        : problem_size(problem), tiled_shape_(ceil_div(problem.m(), tile.m()),
          ceil_div(problem.n(), tile.n()), 1), iterations_per_tile(ceil_div(problem.k(), tile.k())),
          avail_sms(requested < 0 ? sms : std::min(requested, sms)) {
        if constexpr (BandN > 0)
            band_tiles = stream_k_band_tiles(BandN, avail_sms, tile);
        const int tiles = tiled_shape_.m() * tiled_shape_.n();
        const int tail = tiles % avail_sms;
        sk_tiles = tail ? std::min(tiles, avail_sms + tail) : 0;
        sk_iterations = sk_tiles * iterations_per_tile;
        sk_blocks = tail ? std::max(1, std::min(avail_sms, sk_iterations / 2)) : 0;
        sk_waves = ceil_div(sk_blocks, avail_sms);
        dp_blocks = tiles - sk_tiles;
    }

    CUTLASS_HOST_DEVICE GemmCoord tiled_shape() const { return tiled_shape_; }
    CUTLASS_HOST_DEVICE int iters_per_tile() const { return iterations_per_tile; }
    CUTLASS_HOST_DEVICE int sk_regions() const { return int(sk_blocks > 0); }
    CUTLASS_HOST_DEVICE int sk_blocks_per_region() const { return sk_blocks; }

    dim3 get_grid_dims() const { return dim3(dp_blocks + sk_waves * avail_sms); }
    CUTLASS_DEVICE int get_block_idx() const { return int(blockIdx.x); }

    CUTLASS_DEVICE int get_sk_tile_idx(int iter) const { return iter / iterations_per_tile; }

    CUTLASS_DEVICE GemmCoord get_tile_offset(int index) const {
        const int m = tiled_shape_.m(), n = tiled_shape_.n();
        if (m < n)
            return GemmCoord(index % m, index / m, 0);
        const int first = band_tiles ? index / (m * band_tiles) * band_tiles : 0;
        const int width = band_tiles && band_tiles < n - first ? band_tiles : n - first;
        const int local = index - first * m;
        return GemmCoord(local / width, first + local % width, 0);
    }

    CUTLASS_DEVICE int get_sk_block_idx(int iter) const {
        const int base = sk_iterations / sk_blocks;
        const int extra = sk_iterations % sk_blocks;
        const int cut = (base + 1) * extra;
        return iter < cut ? iter / (base + 1) : extra + (iter - cut) / base;
    }

    CUTLASS_DEVICE void get_iter_extents(int block, int& first, int& last) const {
        const int base = sk_iterations / sk_blocks, extra = sk_iterations % sk_blocks;
        first = base * block + min(block, extra);
        last = first + base + int(block < extra);
    }

    CUTLASS_DEVICE int get_first_block_idx(int tile, int block) const {
        if (tile >= sk_tiles)
            return block;
        return get_sk_block_idx(tile * iterations_per_tile);
    }

private:
    static int ceil_div(int count, int size) { return count / size + (count % size != 0); }
};

using ThreadblockSwizzleLeanStreamK = ThreadblockSwizzleLeanStreamKT<>;

template<class T, class = void> struct IsStreamKSwizzle : std::false_type {};
template<class T>
struct IsStreamKSwizzle<T, std::void_t<typename T::StreamkFeature>> : std::true_type {};

template<int M, int N, int K, int WarpM, int WarpN, int WarpK, int Stages, int Alignment = 16,
         class Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>>
struct TileConfig {
    static constexpr int TBM = M, TBN = N, TBK = K;
    static constexpr int WM = WarpM, WN = WarpN, WK = WarpK;
    static constexpr int NumStages = Stages, AlignmentAB = Alignment;
    using ThreadblockSwizzle = Swizzle;
};

template<class... Configs> struct ConfigList {
    static constexpr int size = sizeof...(Configs);
};

template<class Gemm, class Callback, class A, class B>
bool launch_universal(const A* a, const B* b, const Callback& epilogue,
                      int m, int n, int k, cudaStream_t stream) {
    auto arguments = [&](auto... stream_k) {
        return typename Gemm::Arguments(
            GemmUniversalMode::kGemm, GemmCoord(m, n, k), 1, epilogue,
            const_cast<A*>(a), const_cast<B*>(b), nullptr, nullptr,
            int64_t(m) * k, int64_t(n) * k, 0, 0, k, k, 0, 0, stream_k...);
    };
    auto args = [&] {
        if constexpr (IsStreamKSwizzle<typename Gemm::ThreadblockSwizzle>::value)
            return arguments(-1);
        else
            return arguments();
    }();
    constexpr auto success = cutlass::Status::kSuccess;
    Gemm runner;
    if (runner.can_implement(args) != success)
        return false;
    void* scratch = nullptr;
    auto bytes = runner.get_workspace_size(args);
    if (bytes && cudaMallocAsync(&scratch, bytes, stream) != cudaSuccess)
        return false;
    bool ok = runner.initialize(args, scratch, stream) == success && runner(stream) == success;
    return (!scratch || cudaFreeAsync(scratch, stream) == cudaSuccess) && ok;
}
}
