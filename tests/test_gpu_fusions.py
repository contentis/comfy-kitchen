# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout
from tests.conftest import requires_gpu_backend, skip_unless_gfx12_wmma

pytestmark = requires_gpu_backend
DEV = "cuda"


@pytest.fixture
def backend():
    return "hip" if torch.version.hip else "cuda"


@pytest.fixture
def int8_backend(backend):
    if backend == "hip":
        from comfy_kitchen.backends import hip

        if not hip.has_wmma():
            pytest.skip("INT8 projection needs WMMA")
    else:
        from comfy_kitchen.backends import cuda

        if not cuda._CUBLASLT_AVAILABLE:
            pytest.skip("INT8 projection needs cuBLASLt")
    return backend


@pytest.mark.parametrize(("m", "k"), [(64, 3840), (64, 10240), (64, 32768), (513, 32768)])
def test_int8_linear_convrot_large_k_matches_eager(int8_backend, m, k):
    torch.manual_seed(k)
    n = 256
    x = torch.randn(m, k, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(n, k, device=DEV, dtype=torch.bfloat16)
    wq, ws = ck.quantize_int8_rowwise(w)

    with ck.use_backend(int8_backend):
        out = ck.int8_linear(x, wq, ws.reshape(-1), None, torch.bfloat16, convrot=True,
                             convrot_groupsize=256)
    with ck.use_backend("eager"):
        ref = ck.int8_linear(x, wq, ws.reshape(-1), None, torch.bfloat16, convrot=True,
                             convrot_groupsize=256)

    scale = ref.float().abs().max().item()
    assert (out.float() - ref.float()).abs().max().item() < 0.05 * scale


def test_modulated_qkv_is_exact(int8_backend):
    if int8_backend == "hip":
        skip_unless_gfx12_wmma()

    torch.manual_seed(34)
    m, n, k = 64, 11520, 3840
    x = torch.randn((1, m, k), device=DEV, dtype=torch.bfloat16)
    modulation_scale = torch.randn((1, k), device=DEV, dtype=torch.bfloat16) * 0.25
    weight = torch.randint(-127, 128, (n, k), device=DEV, dtype=torch.int8)
    weight_scale = torch.rand(n, device=DEV, dtype=torch.float32) + 0.25

    with ck.use_backend(int8_backend):
        reference = ck.int8_linear(
            x * (1.0 + modulation_scale.unsqueeze(1)),
            weight, weight_scale, None, torch.bfloat16,
            convrot=True, convrot_groupsize=256,
        )
        candidate = ck.int8_linear_modulated(
            x, modulation_scale, weight, weight_scale, None, torch.bfloat16,
            convrot=True, convrot_groupsize=256,
        )

    assert torch.equal(candidate, reference)


def _check_rms_output(candidate, reference, backend, limit):
    if backend == "hip":
        assert torch.equal(candidate, reference)
        return
    # CUDA PyTorch versions use different FP32 reduction trees. A rounding
    # difference before quantization can change an INT8 activation by one.
    diff = candidate.float() - reference.float()
    assert diff.norm() <= limit * reference.float().norm()


def _convrot_int8_weight(n: int, k: int) -> QuantizedTensor:
    return QuantizedTensor.from_float(
        torch.randn(n, k, device=DEV, dtype=torch.bfloat16),
        "TensorWiseINT8Layout", per_channel=True, convrot=True,
        convrot_groupsize=256,
    )


def _modulated_rms(x, norm_weight, eps, modulation_scale):
    normalized = torch.nn.functional.rms_norm(
        x, (x.shape[-1],), norm_weight, eps
    )
    return normalized * (1.0 + modulation_scale.unsqueeze(1))


def test_fused_rms_modulated_matches_unfused(int8_backend):
    if int8_backend == "hip":
        skip_unless_gfx12_wmma()

    torch.manual_seed(36)
    m, n, k = 256, 3840, 3840
    eps = 1.0e-6
    x = torch.randn((1, m, k), device=DEV, dtype=torch.bfloat16)
    norm_weight = torch.rand(k, device=DEV, dtype=torch.bfloat16) + 0.5
    modulation_scale = torch.randn((1, k), device=DEV, dtype=torch.bfloat16) * 0.25
    weight = _convrot_int8_weight(n, k)
    qdata, scale = TensorWiseINT8Layout.get_plain_tensors(weight)
    ptr = weight._qdata.data_ptr()
    original = weight._qdata.clone(), weight._params.scale.clone()

    with torch.inference_mode(), ck.use_backend(int8_backend):
        reference = ck.int8_linear(
            _modulated_rms(x, norm_weight, eps, modulation_scale),
            qdata, scale, None, torch.bfloat16,
            convrot=True, convrot_groupsize=256,
        )
        candidate = TensorWiseINT8Layout.fused_rms_modulated(
            x, weight, None, norm_weight, eps, modulation_scale
        )

    assert candidate is not NotImplemented
    _check_rms_output(candidate, reference, int8_backend, 1e-3)
    assert weight._qdata.data_ptr() == ptr
    assert torch.equal(weight._qdata, original[0])
    assert torch.equal(weight._params.scale, original[1])


@pytest.mark.parametrize(
    ("rows", "width"),
    [(160, 3840), (4096, 3840), (97, 3072)],
)
def test_rms_gated_residual_matches_reference(backend, rows, width):
    torch.manual_seed(8404 + rows + width)
    activation = torch.randn(
        (1, rows, width), device=DEV, dtype=torch.bfloat16)
    residual = torch.randn_like(activation)
    norm_weight = torch.randn(width, device=DEV, dtype=torch.bfloat16)
    gate = torch.tanh(torch.randn(
        (1, 1, width), device=DEV, dtype=torch.bfloat16))
    eps = 1.0e-5
    reference = residual + gate * torch.nn.functional.rms_norm(
        activation, (width,), norm_weight, eps)

    with ck.use_backend(backend):
        candidate = ck.rms_gated_residual(
            activation, norm_weight, residual, gate, eps)

    _check_rms_output(candidate, reference, backend, 1e-4)
