# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends import cuda
from tests.conftest import cuda_backend_available, rel_err


def test_modulated_registration(monkeypatch):
    monkeypatch.setattr(cuda, "_CUBLASLT_AVAILABLE", True)
    monkeypatch.setattr(cuda, "_C", object())
    assert "int8_linear_rms_modulated" not in cuda._build_constraints()
    monkeypatch.setattr(cuda, "_C", type("Ext", (), {"quantize_int8_convrot_modulated": True}))
    caps = cuda._build_constraints()
    for name in ("int8_linear_modulated", "int8_linear_rms_modulated"):
        assert caps[name].params["modulation_scale"].dtypes == {torch.bfloat16}
        assert caps[name].params["x"].dtypes == {torch.bfloat16}


@pytest.mark.parametrize("rms", [False, True])
@pytest.mark.parametrize("m,k,rotate", [
    (1, 256, True), (33, 3840, True), (8, 6144, True), (7, 512, False),
    (3, 16384, True), (3, 16640, True),
])
def test_modulated_projection(m, k, rotate, rms, seed):
    if not cuda_backend_available() or not cuda._CUBLASLT_AVAILABLE:
        pytest.skip("CUDA backend with cuBLASLt required")
    n = 256
    args = {"device": "cuda", "dtype": torch.bfloat16}
    x = torch.randn(1, m, k + 1, **args)[..., 1:]
    scale = torch.randn(1, 1, k, **args) * 0.25
    norm = torch.randn(k, **args)
    weight = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
    ws = torch.rand(n, device="cuda") * 0.001
    bias = torch.randn(n, **args)
    y = torch.nn.functional.rms_norm(x, (k,), norm, 1e-5) if rms else x
    with ck.use_backend("cuda"):
        ref = ck.int8_linear(y * (1 + scale), weight, ws, bias, convrot=rotate)
        op = ck.int8_linear_rms_modulated if rms else ck.int8_linear_modulated
        prefix = (x, norm, 1e-5) if rms else (x,)
        with patch.object(cuda._C, "quantize_int8_convrot_modulated",
                          wraps=cuda._C.quantize_int8_convrot_modulated) as producer:
            actual = op(*prefix, scale, weight, ws, bias, convrot=rotate)
            assert producer.call_count == int(rotate and k <= 16384)
        assert actual.shape == ref.shape
        assert torch.isfinite(actual).all()
        assert rel_err(actual, ref) < 0.03
        with pytest.raises(ValueError, match="modulation_scale"):
            op(*prefix, scale.expand(2, 1, k), weight, ws, convrot=rotate)
