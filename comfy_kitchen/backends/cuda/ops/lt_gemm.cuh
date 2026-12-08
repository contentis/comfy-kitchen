#pragma once
#include "../cublaslt_runtime.h"
#include <stdexcept>
#include <cstdint>

namespace kitchen_lt {
inline auto& api = comfy::CublasLtRuntime::instance;

inline void check(cublasStatus_t status, const char* message = "cuBLAS error: ") {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(message) + std::to_string(status));
}

inline void require_runtime() {
    if (!api().is_available())
        throw std::runtime_error("cuBLASLt not available: " + api().error_message());
}

inline cublasLtHandle_t handle() {
    thread_local cublasLtHandle_t value{};
    if (!value) check(api().cublasLtCreate(&value), "cuBLAS handle creation error: ");
    return value;
}

struct Plan {
    cublasLtMatmulDesc_t operation{};
    cublasLtMatrixLayout_t weight{}, input{}, output{};
    cublasLtMatmulAlgo_t algorithm{};
    size_t bytes;
    Plan(size_t workspace) : bytes(workspace) {}
    Plan(const Plan&) = delete;
    ~Plan() {
        auto& lt = api();
        if (output) lt.cublasLtMatrixLayoutDestroy(output);
        if (input) lt.cublasLtMatrixLayoutDestroy(input);
        if (weight) lt.cublasLtMatrixLayoutDestroy(weight);
        if (operation) lt.cublasLtMatmulDescDestroy(operation);
    }

    template<class T>
    void set(cublasLtMatmulDescAttributes_t attr, T value) {
        check(api().cublasLtMatmulDescSetAttribute(operation, attr, &value, sizeof(value)));
    }

    void configure(int64_t m, int64_t n, int64_t k, cudaDataType_t ab, cudaDataType_t cd,
                   cublasComputeType_t compute, cudaDataType_t scale) {
        auto& lt = api();
        check(lt.cublasLtMatmulDescCreate(&operation, compute, scale));
        set(CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
        set(CUBLASLT_MATMUL_DESC_TRANSB, CUBLAS_OP_N);
        // Row-major M x N output is column-major N x M.
        check(lt.cublasLtMatrixLayoutCreate(&weight, ab, k, n, k));
        check(lt.cublasLtMatrixLayoutCreate(&input, ab, k, m, k));
        check(lt.cublasLtMatrixLayoutCreate(&output, cd, n, m, n));
    }

    cublasStatus_t choose(int& count) {
        struct Preference {
            cublasLtMatmulPreference_t value{};
            ~Preference() { if (value) api().cublasLtMatmulPreferenceDestroy(value); }
        } pref;
        auto& lt = api();
        check(lt.cublasLtMatmulPreferenceCreate(&pref.value));
        check(lt.cublasLtMatmulPreferenceSetAttribute(pref.value,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes)));
        cublasLtMatmulHeuristicResult_t best{};
        auto status = lt.cublasLtMatmulAlgoGetHeuristic(handle(), operation, weight, input,
            output, output, pref.value, 1, &best, &count);
        if (count) algorithm = best.algo;
        return status;
    }

    void run(const void* a, const void* b, void* d, const void* alpha, const void* beta,
             void* workspace, cudaStream_t stream) const {
        check(api().cublasLtMatmul(handle(), operation, alpha, b, weight, a, input,
            beta, d, output, d, output, &algorithm, workspace, bytes, stream));
    }
};
}
