// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cstdint>

#ifdef COMFY_HAVE_CUTLASS
#include "cutlass/conv/kernel/default_conv3d_fprop_with_broadcast.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/epilogue/thread/linear_combination_residual_block.h"

namespace {
using Half = cutlass::half_t;
using Layout = cutlass::layout::TensorNDHWC;
using Coord = cutlass::Tensor5DCoord;
template<int M, int N, int K> using Tile = cutlass::gemm::GemmShape<M,N,K>;

struct Convolution {
    Coord filter;
    Layout x_layout, y_layout, residual_layout;
    cutlass::conv::Conv3dProblemSize problem;
    Half *x, *w, *bias, *residual, *y;
    int channels;

    static Layout layout(Coord shape, int w, int h, int d, int n) {
        return h ? Layout(w,h,d,n) : Layout::packed(shape);
    }

    template<int M, int N, int Warp, int Stages, class Acc>
    bool run(cudaStream_t stream) const {
        using namespace cutlass;
        using Epilogue = epilogue::thread::LinearCombinationResidualBlock<
            Half, Acc, float, Half, 8, epilogue::thread::Identity, plus, epilogue::thread::Identity>;
        using Kernel = typename conv::kernel::DefaultConv3dFpropWithBroadcast<
            Half, Layout, Half, Layout, Half, Layout, Acc, arch::OpClassTensorOp, arch::Sm80,
            Tile<M,N,32>, Tile<Warp,Warp,32>, Tile<16,8,16>, Epilogue,
            gemm::threadblock::GemmIdentityThreadblockSwizzle<>, Stages,
            arch::OpMultiplyAdd, conv::IteratorAlgorithm::kOptimized>::Kernel;
        using Op = conv::device::ImplicitGemmConvolution<Kernel>;
        typename Op::Arguments args(problem, {x, x_layout}, {w, Layout::packed(filter)},
            {residual, residual_layout}, {y, y_layout}, typename Epilogue::Params(1.f,1.f),
            conv::SplitKMode::kSerial, bias, nullptr, 0, channels);
        Op op;
        constexpr auto ok = Status::kSuccess;
        return op.can_implement(args) == ok && !Op::get_workspace_size(args) &&
            op.initialize(args, nullptr, stream) == ok && op.run(stream) == ok;
    }
};

int choose(int64_t rows, int channels, int64_t depth) {
    auto tiles = [=](int m, int n) { return ((rows+m-1)/m) * ((int64_t(channels)+n-1)/n); };
    bool small = tiles(128,128) < 128;
    if (depth > 16384 || (small && depth > 8192))
        return small && tiles(64,64) >= 16 ? 2 : -1;
    if (channels >= 256 && tiles(128,256) >= 128) return 0;
    return small ? -1 : 1;
}
}
#endif

extern "C" bool launch_cutlass_fp16_conv3d(
    const void* x, const void* w, const void* bias, const void* residual, bool residual_full, void* y,
    int n, int d, int h, int width, int c, int k, int t, int r, int s, int z, int p, int q,
    int sd, int sh, int sw, int config, int xw, int xh, int xd, int xn,
    int yw, int yh, int yd, int yn, cudaStream_t stream) {
#ifdef COMFY_HAVE_CUTLASS
    if (c % 8 || k % 8 || config >= 3) return false;
    if (config < 0) config = choose(int64_t(n)*z*p*q, k, int64_t(c)*t*r*s);
    if (config < 0) return false;
    Coord input(n,d,h,width,c), filter(k,t,r,s,c), output(n,z,p,q,k);
    auto ptr = [](const void* addr) { return static_cast<Half*>(const_cast<void*>(addr)); };
    Convolution op{filter, Convolution::layout(input,xw,xh,xd,xn),
        Convolution::layout(output,yw,yh,yd,yn),
        residual_full ? Layout::packed(output) : Layout(0,0,0,0),
        {input, filter, cutlass::make_Coord(0,0,0), cutlass::make_Coord(sd,sh,sw),
         cutlass::make_Coord(1,1,1), output, cutlass::conv::Mode::kCrossCorrelation, 1, 1},
        ptr(x), ptr(w), ptr(bias), ptr(residual), ptr(y), k};
    switch (config) {
        case 0: return op.run<128,256,64,3,Half>(stream);
        case 1: return op.run<128,128,64,4,Half>(stream);
        case 2: return op.run<64,64,32,4,float>(stream);
    }
#endif
    return false;
}
