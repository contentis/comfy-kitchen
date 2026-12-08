// SPDX-License-Identifier: Apache-2.0
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace nb = nanobind;
namespace {
template<class... Scalar> using Gpu = nb::ndarray<Scalar..., nb::device::cuda, nb::c_contig>;
using Tensor = Gpu<>;
using Bytes = Gpu<int8_t>;
using Scales = Gpu<float>;
using Length = Gpu<int64_t>;
constexpr nb::dlpack::dtype bf16{uint8_t(nb::dlpack::dtype_code::Bfloat), 16, 1};
constexpr int channels = 256;
constexpr int page_group = 64;
}

extern "C" {
void launch_int8_decode_quant_q(const void*, int8_t*, float*, int, int, int, cudaStream_t);
using QuantPage = void(const void*, int8_t*, float*, const int64_t*, int, int, int, int, int, bool, cudaStream_t);
QuantPage launch_int8_decode_quant_k;
QuantPage launch_int8_decode_quant_v;
void launch_int8_decode(int8_t*, int8_t*, int8_t*, float*, float*, float*, const int64_t*,
    void*, float*, void*, float*, int, int, int, int, int, int, cudaStream_t);
}

namespace {
void update(Tensor key, Tensor value, Bytes k, Bytes v, Scales ks, Scales vs, Length length,
            bool initialize, uintptr_t stream_ptr) {
    if (key.ndim() != 4 || value.ndim() != 4 || k.ndim() != 5 || v.ndim() != 5)
        throw std::runtime_error("Invalid int8 decode cache tensors");
    const auto batch = key.shape(0), heads = key.shape(1), tokens = key.shape(2);
    const auto pages = k.shape(1), page_size = k.shape(3);
    const auto cache_size = k.size();
    if (key.dtype() != bf16 || value.dtype() != bf16 || key.shape(3) != channels ||
        value.size() != key.size() || k.shape(0) != batch || k.shape(2) != heads ||
        k.shape(4) != channels || !page_size || page_size % page_group ||
        pages * page_size < tokens || v.size() != cache_size ||
        ks.size() != cache_size / (page_group * channels) * 4 ||
        vs.size() != cache_size / page_size || length.size() != 1)
        throw std::runtime_error("Invalid int8 decode cache tensors");
    const auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    auto quantize = [&](QuantPage* run, Tensor src, Bytes dst, Scales scale) {
        run(src.data(), dst.data(), scale.data(), length.data(), batch, heads,
            tokens, pages, page_size, initialize, stream);
    };
    quantize(launch_int8_decode_quant_k, key, k, ks);
    quantize(launch_int8_decode_quant_v, value, v, vs);
    if (auto status = cudaGetLastError(); status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

void decode(Tensor query, Bytes qi, Scales qs, Bytes k, Bytes v, Scales ks, Scales vs,
            Length length, Tensor partial, Scales lse, Tensor out, Scales out_lse,
            int seq, uintptr_t stream_ptr) {
    if (query.ndim() != 4 || k.ndim() != 5)
        throw std::runtime_error("Invalid int8 decode query or workspace");
    auto batch = query.shape(0), heads = query.shape(1), rows = query.shape(2);
    auto elements = query.size(), pages = k.shape(1);
    if (query.shape(3) != channels || rows > page_group || seq < 1 || rows % seq ||
        query.dtype() != bf16 || partial.dtype() != bf16 || out.dtype() != bf16 ||
        qi.size() != elements || qs.size() != batch * heads * page_group ||
        k.shape(0) != batch || k.shape(2) != heads || length.size() != 1 ||
        partial.size() != elements * pages || lse.size() != partial.size() / channels ||
        out.size() != elements || out_lse.size() != elements / channels)
        throw std::runtime_error("Invalid int8 decode query or workspace");
    const auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    launch_int8_decode_quant_q(query.data(), qi.data(), qs.data(), batch, heads, rows, stream);
    launch_int8_decode(qi.data(), k.data(), v.data(), qs.data(), ks.data(), vs.data(),
        length.data(), partial.data(), lse.data(), out.data(), out_lse.data(),
        batch, heads, rows, pages, k.shape(3), seq, stream);
}
}

void register_int8_decode(nb::module_& module) {
    module.def("_int8_decode_update", &update);
    module.def("_int8_decode", &decode);
}
