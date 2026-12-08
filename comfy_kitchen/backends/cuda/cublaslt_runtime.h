// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cublasLt.h>
#include <string>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#define COMFY_LT_SYMBOLS(X) \
    X(cublasLtCreate) \
    X(cublasLtDestroy) \
    X(cublasLtMatmul) \
    X(cublasLtMatmulDescCreate) \
    X(cublasLtMatmulDescDestroy) \
    X(cublasLtMatmulDescSetAttribute) \
    X(cublasLtMatrixLayoutCreate) \
    X(cublasLtMatrixLayoutDestroy) \
    X(cublasLtMatmulPreferenceCreate) \
    X(cublasLtMatmulPreferenceDestroy) \
    X(cublasLtMatmulPreferenceSetAttribute) \
    X(cublasLtMatmulAlgoGetHeuristic)

namespace comfy {
class CublasLtRuntime {
public:
    static CublasLtRuntime& instance() {
        static CublasLtRuntime library;
        return library;
    }

    bool is_available() const { return handle && diagnostic.empty(); }
    const std::string& error_message() const { return diagnostic; }

#define COMFY_LT_DECLARE(name) using name##_t = decltype(&::name); name##_t name{};
    COMFY_LT_SYMBOLS(COMFY_LT_DECLARE)
#undef COMFY_LT_DECLARE

private:
#ifdef _WIN32
    HMODULE handle{};
    static constexpr const char* names[]{"cublasLt64_13.dll", "cublasLt64.dll"};
    void open(const char* name) { handle = LoadLibraryA(name); }
    auto symbol(const char* name) { return GetProcAddress(handle, name); }
    void close() { FreeLibrary(handle); }
    static std::string loader_error() { return {}; }
#else
    void* handle{};
    static constexpr const char* names[]{"libcublasLt.so.13", "libcublasLt.so"};
    void open(const char* name) { handle = dlopen(name, RTLD_GLOBAL | RTLD_NOW); }
    auto symbol(const char* name) { return dlsym(handle, name); }
    void close() { dlclose(handle); }
    static std::string loader_error() {
        const char* detail = dlerror();
        return detail ? std::string(": ") + detail : std::string{};
    }
#endif
    std::string diagnostic;

    template<class Pointer>
    bool resolve(Pointer& pointer, const char* name) {
        pointer = reinterpret_cast<Pointer>(symbol(name));
        if (!pointer)
            diagnostic = std::string("Failed to load symbol: ") + name + loader_error();
        return pointer != nullptr;
    }

    CublasLtRuntime() {
        for (auto name : names) {
            open(name);
            if (handle)
                break;
        }
        if (!handle) {
            diagnostic = "cuBLASLt 13.x library not found (requires CUDA 13+)" + loader_error();
            return;
        }
#define COMFY_LT_LOAD(name) || !resolve(name, #name)
        if (false COMFY_LT_SYMBOLS(COMFY_LT_LOAD)) {
#undef COMFY_LT_LOAD
            close();
            handle = nullptr;
#define COMFY_LT_CLEAR(name) name = nullptr;
            COMFY_LT_SYMBOLS(COMFY_LT_CLEAR)
#undef COMFY_LT_CLEAR
        }
    }

    ~CublasLtRuntime() {
        if (handle)
            close();
    }
    CublasLtRuntime(const CublasLtRuntime&) = delete;
    CublasLtRuntime& operator=(const CublasLtRuntime&) = delete;
};
}
#undef COMFY_LT_SYMBOLS
