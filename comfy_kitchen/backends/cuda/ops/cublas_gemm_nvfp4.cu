// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "lt_gemm.cuh"
#include "dtype_dispatch.cuh"
#include "utils.cuh"

extern "C" void launch_cublas_gemm_blockwise_fp4_kernel(const void* weight, const void* weight_scales,
    const void* input, const void* input_scales, void* output, const void* bias,
    int64_t m, int64_t n, int64_t k, const float* alpha, int dtype,
    void* workspace, bool accumulate, cudaStream_t stream) {
    using namespace kitchen_lt;
    require_runtime();
    k = (k / 2) * 2;
    if (!m || !n || !k) throw std::runtime_error("Tensor dimensions must be non-zero");
#if CUDA_VERSION >= 12090
    Plan plan(workspace ? 32 * 1024 * 1024 : 0);
    plan.configure(m, n, k, CUDA_R_4F_E2M1, comfy::dtype_code_to_cuda_type(dtype),
        CUBLAS_COMPUTE_32F, CUDA_R_32F);
    plan.set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
    plan.set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
    plan.set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, weight_scales);
    plan.set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, input_scales);
    plan.set(CUBLASLT_MATMUL_DESC_SCALE_TYPE, CUDA_R_32F);
    plan.set(CUBLASLT_MATMUL_DESC_POINTER_MODE, CUBLASLT_POINTER_MODE_DEVICE);
    if (bias) {
        plan.set(CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias);
        plan.set(CUBLASLT_MATMUL_DESC_EPILOGUE, CUBLASLT_EPILOGUE_BIAS);
    }
    int count = 0;
    auto status = plan.choose(count);
    if (status == CUBLAS_STATUS_NOT_SUPPORTED)
        throw std::runtime_error("Unable to find suitable cuBLAS GEMM algorithm");
    check(status);
    if (!count) throw std::runtime_error("Unable to find any suitable algorithms");
    plan.run(input, weight, output, alpha, comfy::gemm_coefficient(accumulate), workspace, stream);
#else
    throw std::runtime_error("NVFP4 cuBLAS GEMM requires CUDA 12.9 or later.");
#endif
}
