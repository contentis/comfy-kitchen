// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "lt_gemm.cuh"
#include <array>
#include <map>
#include <memory>

extern "C" void launch_cublas_gemm_int8_kernel(const void* input, const void* weight,
    void* output, int64_t m, int64_t n, int64_t k, void* workspace,
    int64_t bytes, cudaStream_t stream) {
    using namespace kitchen_lt;
    require_runtime();
    if (!m || !n || !k) return;

    thread_local std::map<std::array<int64_t, 4>, std::unique_ptr<Plan>> cache;
    auto key = std::array<int64_t, 4>{m, n, k, bytes > 0 ? bytes : 0};
    auto it = cache.find(key);
    if (it == cache.end()) {
        auto plan = std::make_unique<Plan>(key.back());
        plan->configure(m, n, k, CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I, CUDA_R_32I);
        int count = 0;
        auto status = plan->choose(count);
        if (status == CUBLAS_STATUS_NOT_SUPPORTED || !count)
            throw std::runtime_error("INT8 GEMM not supported on this GPU for these dimensions (requires SM >= 7.5, and dimensions multiple of 4).");
        check(status, "cuBLAS heuristic error: ");
        it = cache.emplace(key, std::move(plan)).first;
    }
    const int32_t alpha = 1, beta = 0;
    it->second->run(input, weight, output, &alpha, &beta, workspace, stream);
}
