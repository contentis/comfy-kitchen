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
namespace ct = cutlass;
namespace ep = ct::epilogue::threadblock;
using H = ct::half_t;
using Row = ct::layout::RowMajor;
using Col = ct::layout::ColumnMajor;
using Broadcast = cute::Stride<cute::_0,cute::_1,int32_t>;
using Matrix = cute::Stride<int64_t,cute::_1,int64_t>;
template<int M, int N, int K> using Tile = ct::gemm::GemmShape<M,N,K>;

struct Linear {
    const void *a, *b, *bias, *scale, *residual;
    void* out;
    int64_t m,n,k;
    cudaStream_t stream;

    template<bool Residual, int N, int Stages, class Swizzle>
    bool run() const {
        using TB = Tile<128,N,32>;
        using Warp = Tile<64,64,32>;
        using Threads = ep::OutputTileThreadLayout<TB,Warp,H,8,1>;
        constexpr auto round = ct::FloatRoundStyle::round_to_nearest;
        using Column = ep::VisitorRowBroadcast<Threads,H,Broadcast>;
        using Load = ep::VisitorAuxLoad<Threads,H,Matrix>;
        using Store = ep::VisitorAuxStore<Threads,H,round,Matrix>;
        using Add = ep::VisitorCompute<ct::plus,H,float,round>;
        using WideAdd = ep::VisitorCompute<ct::plus,float,float,round>;
        using Mul = ep::VisitorCompute<ct::multiplies,float,float,round>;
        using Affine = ep::Sm80EVT<std::conditional_t<Residual,WideAdd,Add>,ep::VisitorAccFetch,Column>;
        using Scaled = ep::Sm80EVT<Mul,Affine,Column>;
        using Sum = ep::Sm80EVT<Add,Scaled,Load>;
        using Callbacks = ep::Sm80EVT<Store,std::conditional_t<Residual,Sum,Affine>>;
        using Kernel = typename ct::gemm::kernel::DefaultGemmWithVisitor<
            H,Row,ct::ComplexTransform::kNone,8,H,Col,ct::ComplexTransform::kNone,8,H,Row,8,
            H,float,ct::arch::OpClassTensorOp,ct::arch::Sm80,TB,Warp,Tile<16,8,16>,
            Callbacks,Swizzle,Stages,ct::arch::OpMultiplyAdd,1>::GemmKernel;
        using Gemm = ct::gemm::device::GemmUniversalAdapter<Kernel>;
        auto ptr = [](const void* p) { return static_cast<H*>(const_cast<void*>(p)); };
        Broadcast row{cute::_0{},cute::_1{},int(n)};
        Matrix matrix{n,cute::_1{},m*n};
        typename Affine::Arguments affine{{},{ptr(bias),H(0),row},{}};
        typename Store::Arguments dest{ptr(out),matrix};
        if constexpr (Residual) {
            typename Callbacks::Arguments args{{{affine,{ptr(scale),H(0),row},{}},
                {ptr(residual),H(0),matrix},{}},dest};
            return comfy_cutlass::launch_universal<Gemm>(ptr(a),ptr(b),args,m,n,k,stream);
        } else {
            typename Callbacks::Arguments args{affine,dest};
            return comfy_cutlass::launch_universal<Gemm>(ptr(a),ptr(b),args,m,n,k,stream);
        }
    }

    template<bool Residual>
    bool dispatch() const {
        if (!m || !n) return true;
        if (!k || k % 8 || n % 8 || m > 8192) return false;
        if constexpr (Residual)
            if (!scale || !residual) return false;
        int choice = k > 4096 ? 2 : (n <= 3072 || n > 8192 ? 0 : 1);
        int width = choice == 0 ? 256 : 128;
        auto tiles = ((m+127)/128)*((n+width-1)/width);
        if (tiles < (choice == 2 ? 32 : 96)) return false;
        using Default = ct::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
        auto launch = [&](int cfg) {
            switch (cfg) {
                case 0: return run<Residual,256,3,Default>();
                case 1: return run<Residual,128,4,Default>();
                default: return run<Residual,128,4,comfy_cutlass::ThreadblockSwizzleLeanStreamK>();
            }
        };
        if (launch(choice)) return true;
        for (int i = 0; i < 3; ++i)
            if (i != choice && launch(i)) return true;
        return false;
    }
};
}
#endif

extern "C" bool launch_cutlass_fp16_linear(const void* a, const void* b, const void* bias,
    void* out, int64_t m, int64_t n, int64_t k, cudaStream_t stream) {
#ifdef COMFY_HAVE_CUTLASS
    return Linear{a,b,bias,nullptr,nullptr,out,m,n,k,stream}.dispatch<false>();
#else
    return false;
#endif
}

extern "C" bool launch_cutlass_fp16_linear_residual(const void* a, const void* b, const void* bias,
    const void* scale, const void* residual, void* out, int64_t m, int64_t n, int64_t k, cudaStream_t stream) {
#ifdef COMFY_HAVE_CUTLASS
    return Linear{a,b,bias,scale,residual,out,m,n,k,stream}.dispatch<true>();
#else
    return false;
#endif
}
