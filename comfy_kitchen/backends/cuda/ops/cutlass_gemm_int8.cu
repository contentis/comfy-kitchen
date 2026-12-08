// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cstdint>

#ifdef COMFY_HAVE_CUTLASS
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cutlass_gemm_common.cuh"

namespace {
namespace epi = cutlass::epilogue::threadblock;
using namespace comfy_cutlass;
using cute::_0;
using cute::_1;
using Band = ThreadblockSwizzleLeanStreamKT<32>;
using Tiles = ConfigList<
    TileConfig<128, 256, 64, 64, 64, 64, 3>, TileConfig<128, 128, 64, 64, 64, 64, 4>,
    TileConfig<64, 128, 64, 32, 64, 64, 4>, TileConfig<64, 256, 64, 32, 64, 64, 3>,
    TileConfig<32, 256, 64, 32, 64, 64, 4>, TileConfig<32, 128, 64, 32, 64, 64, 4>,
    TileConfig<16, 128, 64, 16, 64, 64, 4>, TileConfig<64, 128, 128, 32, 64, 128, 3>,
    TileConfig<128, 64, 128, 64, 32, 128, 3>, TileConfig<64, 128, 64, 32, 64, 64, 4, 8>,
    TileConfig<32, 128, 64, 32, 64, 64, 4, 8>, TileConfig<16, 128, 64, 16, 64, 64, 4, 8>,
    TileConfig<128, 128, 64, 64, 64, 64, 4, 16, Band>,
    TileConfig<128, 256, 64, 64, 64, 64, 3, 16, Band>>;

int config_for(int m, int n, int k) {
    if (k % 16)
        return 9;
    int64_t area = int64_t(m) * n, weights = int64_t(n) * k, activation = int64_t(m) * k;
    int config;
    if (n > 24832)
        config = weights <= int64_t(m) * 11096 || area <= 108003328 ? 0 : 13;
    else if (area <= 259072)
        config = k <= 7296 ? 6 : 12;
    else if (area <= 1477632)
        config = weights <= 16252928 ? 2 : 12;
    else if (area <= 4193792)
        config = weights <= 5275648 ? 1 : 12;
    else
        config = activation <= int64_t(n) * 5675 ? 0 : 13;

    if (config > 1)
        return config;
    int64_t mt = (int64_t(m) + 127) / 128, nt = (int64_t(n) + 255) / 256;
    int64_t l2_threshold = std::max(int64_t(device_l2_bytes()) * 3 / 4, int64_t(48) << 20);
    if (mt >= nt && activation > l2_threshold)
        return 13;
    double sms = device_sm_count();
    double large = mt * nt / sms, small = mt * ((int64_t(n) + 127) / 128) / sms;
    return std::ceil(large) / large <= 1.08 * std::ceil(small) / small ? 0 : 1;
}

struct Problem {
    const void *a, *b, *xscale, *wscale, *bias, *gate, *residual;
    void* out;
    int m, n, k;
    int64_t pitch;
    cudaStream_t stream;
};

template<template<class> class Operation, class Out = float>
using Compute = epi::VisitorCompute<Operation, Out, float, cutlass::FloatRoundStyle::round_to_nearest>;

template<class Out, class Tile, bool Residual>
bool execute(const Problem& p) {
    using Block = cutlass::gemm::GemmShape<Tile::TBM, Tile::TBN, Tile::TBK>;
    using Warp = cutlass::gemm::GemmShape<Tile::WM, Tile::WN, Tile::WK>;
    constexpr int align_out = 128 / cutlass::sizeof_bits<Out>::value;
    using Threads = epi::OutputTileThreadLayout<Block, Warp, Out, align_out, 1>;
    using Row = cute::Stride<_0, _1, int32_t>;
    using Column = cute::Stride<_1, _0, int32_t>;
    using Matrix = cute::Stride<int64_t, _1, int64_t>;
    using X = epi::VisitorColBroadcast<Threads, float, Column>;
    using W = epi::VisitorRowBroadcast<Threads, float, Row>;
    using Bias = epi::VisitorRowBroadcast<Threads, Out, Row>;
    using Load = epi::VisitorAuxLoad<Threads, Out, Matrix>;
    using Write = epi::VisitorAuxStore<Threads, Out, cutlass::FloatRoundStyle::round_to_nearest, Matrix>;
    using Product = Compute<cutlass::multiplies>;
    using Add = Compute<cutlass::plus, Out>;
    using InputScaled = epi::Sm80EVT<Product, epi::VisitorAccFetch, X>;
    using WeightScaled = epi::Sm80EVT<Product, InputScaled, W>;
    using Linear = epi::Sm80EVT<Add, WeightScaled, Bias>;
    using Gated = epi::Sm80EVT<Product, Linear, Bias>;
    using WithResidual = epi::Sm80EVT<Add, Gated, Load>;
    using Result = std::conditional_t<Residual, WithResidual, Linear>;
    using Tree = epi::Sm80EVT<Write, Result>;
    using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        int8_t, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, Tile::AlignmentAB,
        int8_t, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, Tile::AlignmentAB,
        Out, cutlass::layout::RowMajor, align_out, int32_t, float, cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80, Block, Warp, cutlass::gemm::GemmShape<16, 8, 32>,
        Tree, typename Tile::ThreadblockSwizzle, Tile::NumStages,
        cutlass::arch::OpMultiplyAddSaturate, 1>::GemmKernel;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

    auto ptr = [](const void* input) { return static_cast<Out*>(const_cast<void*>(input)); };
    typename InputScaled::Arguments row{{}, {static_cast<float*>(const_cast<void*>(p.xscale)), 0.f, {_1{}, _0{}, p.m}}, {}};
    typename WeightScaled::Arguments weighted{row, {static_cast<float*>(const_cast<void*>(p.wscale)), 0.f, {_0{}, _1{}, p.n}}, {}};
    typename Linear::Arguments linear{weighted, {ptr(p.bias), Out(0), {_0{}, _1{}, p.n}}, {}};
    Matrix stride{p.pitch, _1{}, p.m * p.pitch};
    auto result = [&]() -> typename Result::Arguments {
        if constexpr (Residual) {
            typename Gated::Arguments gated{linear, {ptr(p.gate), Out(0), {_0{}, _1{}, p.n}}, {}};
            return {gated, {ptr(p.residual), Out(0), stride}, {}};
        } else {
            return linear;
        }
    }();
    typename Tree::Arguments args{result, {static_cast<Out*>(p.out), stride}};
    return launch_universal<Gemm>(static_cast<const int8_t*>(p.a), static_cast<const int8_t*>(p.b),
                                  args, p.m, p.n, p.k, p.stream);
}

template<class T, bool Residual, class... Tile>
bool run(const Problem& p, int config, ConfigList<Tile...>) {
    static constexpr bool (*entries[])(const Problem&) = {execute<T, Tile, Residual>...};
    if (config >= 0)
        return config < sizeof...(Tile) && entries[config](p);
    int preferred = config_for(p.m, p.n, p.k);
    if (entries[preferred](p))
        return true;
    constexpr int aligned[]{2, 12, 0, 13, 1, 6, 8, 7, 3, 4, 5};
    constexpr int unaligned[]{9, 10, 11};
    const int* fallback = p.k % 16 ? unaligned : aligned;
    for (int i = 0, count = p.k % 16 ? 3 : 11; i < count; ++i)
        if (fallback[i] != preferred && entries[fallback[i]](p))
            return true;
    return false;
}
}
#endif

namespace {
bool submit(const void* a, const void* b, const void* xs, const void* ws, const void* bias,
            const void* gate, const void* residual, void* out, int64_t m, int64_t n, int64_t k,
            int64_t pitch, int dtype, cudaStream_t stream, bool fused, bool fixed = false, int config = -1) {
#ifdef COMFY_HAVE_CUTLASS
    if (!m || !n)
        return true;
    if (!k)
        return !fused;
    if (pitch < n || (fused && (!gate || !residual)) || (fixed && (dtype != 2 || config < 0)))
        return false;
    Problem p{a, b, xs, ws, bias, gate, residual, out, int(m), int(n), int(k), pitch, stream};
    auto typed = [&](auto value) {
        using T = decltype(value);
        return fused ? run<T, true>(p, config, Tiles{}) : run<T, false>(p, config, Tiles{});
    };
    if (dtype == 0) return typed(float{});
    if (dtype == 1) return typed(cutlass::half_t{});
    if (dtype == 2) return typed(cutlass::bfloat16_t{});
#endif
    return false;
}
}

extern "C" int cutlass_int8_selected_config(int64_t m, int64_t n, int64_t k) {
#ifdef COMFY_HAVE_CUTLASS
    return config_for(m, n, k);
#else
    return -1;
#endif
}

extern "C" bool launch_cutlass_int8_dequant(
    const void* a, const void* b, const void* xs, const void* ws, const void* bias, void* out,
    int64_t m, int64_t n, int64_t k, int dtype, cudaStream_t stream) {
    return submit(a, b, xs, ws, bias, nullptr, nullptr, out, m, n, k, n, dtype, stream, false);
}

extern "C" bool launch_cutlass_int8_dequant_strided(
    const void* a, const void* b, const void* xs, const void* ws, const void* bias, void* out,
    int64_t m, int64_t n, int64_t k, int64_t pitch, int dtype, cudaStream_t stream) {
    return submit(a, b, xs, ws, bias, nullptr, nullptr, out, m, n, k, pitch, dtype, stream, false);
}

extern "C" bool launch_cutlass_int8_dequant_config(
    const void* a, const void* b, const void* xs, const void* ws, void* out,
    int64_t m, int64_t n, int64_t k, int dtype, int config, cudaStream_t stream) {
    return submit(a, b, xs, ws, nullptr, nullptr, nullptr, out, m, n, k, n, dtype, stream, false, true, config);
}

extern "C" bool launch_cutlass_int8_dequant_residual(
    const void* a, const void* b, const void* xs, const void* ws, const void* bias, const void* gate,
    const void* residual, void* out, int64_t m, int64_t n, int64_t k, int dtype, cudaStream_t stream) {
    return submit(a, b, xs, ws, bias, gate, residual, out, m, n, k, n, dtype, stream, true);
}
