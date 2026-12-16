# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch

import pytest
import torch

from comfy_kitchen.backends import cuda
from comfy_kitchen.tensor.int8_utils import _build_hadamard
from tests.conftest import cuda_backend_available


@pytest.mark.parametrize("k", [16640, 20480, 28672, 32768, 53248])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_wide_quantizer(k, dtype, seed, cuda_available):
    if not cuda_backend_available():
        pytest.skip("compiled CUDA backend required")
    x = torch.randn((7, k), device="cuda", dtype=dtype)
    x[0].zero_()
    x[-1, -1] = 100
    expected = cuda.quantize_int8_convrot_staged(x, 256)
    # Force three rows per launch and a one-row tail.
    with patch.object(cuda, "_CONVROT_WORKSPACE_BYTES", 3 * (k * x.element_size() + 4 * (k // 256))):
        q, scales = cuda.quantize_int8_convrot_staged(x, 256)
    torch.testing.assert_close((q, scales), expected, atol=0, rtol=0)
    h = _build_hadamard(256, device=x.device, dtype=torch.float32)
    reference = (x.float().reshape(-1, 256) @ h).reshape_as(x)
    error = (q.float() * scales - reference).norm() / reference.norm()
    assert error.item() < 0.02


@pytest.mark.parametrize("k,staged", [(16384, False), (16640, True), (53248, True)])
def test_wide_linear_dispatch(k, staged, seed, cuda_available):
    if not cuda_backend_available():
        pytest.skip("compiled CUDA backend required")
    x = torch.randn((21, k), device="cuda", dtype=torch.bfloat16)
    weight = torch.randint(-127, 128, (128, k), device=x.device, dtype=torch.int8)
    scale = torch.full((128,), 0.001, device=x.device)
    with patch.object(cuda, "quantize_int8_convrot_staged", wraps=cuda.quantize_int8_convrot_staged) as quant:
        result = cuda.int8_linear(x, weight, scale, convrot=True)
    assert quant.called == staged
    q, scales = cuda.quantize_int8_convrot_staged(x, 256)
    ref = (q.float() @ weight.float().T) * scales * scale
    assert (result.float() - ref).norm() / ref.norm() < 0.025
