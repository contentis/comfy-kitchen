# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.backends import cuda
from comfy_kitchen.backends.eager.residual import rms_gated_residual as reference

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or not cuda._EXT_AVAILABLE,
    reason="requires the CUDA extension",
)


@pytest.mark.parametrize("width", [128, 3072, 3840, 4100, 6144, 8192, 16384])
def test_cuda_rms_gated_residual(width):
    torch.manual_seed(width)
    x = torch.randn(1, 97, width, device="cuda", dtype=torch.bfloat16)
    x[:, 0].zero_()
    w = torch.randn_like(x[0, 0])
    residual = torch.randn_like(x)
    gate = torch.randn_like(x[:, :1]).tanh()
    expected = reference(x, w, residual, gate)
    with ck.use_backend("cuda"), patch.object(
        cuda._C, "rms_gated_residual", wraps=cuda._C.rms_gated_residual
    ) as native:
        out = ck.rms_gated_residual(x, w, residual, gate)
        native.assert_called_once()
        normalized = ck.rms_gated_residual(x, w, torch.zeros_like(x), torch.ones_like(w))
    # The gate and residual must round separately.
    torch.testing.assert_close(out, residual + gate * normalized, atol=0, rtol=0)
    torch.testing.assert_close(out, expected, atol=0.03125, rtol=0.015625)


@pytest.mark.parametrize("rows,width,offset", [(3, 258, 0), (3, 256, 1), (3, 16388, 0), (1, 16384, 0)])
def test_cuda_rms_gated_residual_fallback(rows, width, offset):
    x = torch.randn(width * rows + offset, device="cuda", dtype=torch.bfloat16)[offset:].view(1, rows, width)
    w = torch.randn_like(x[0, 0])
    residual = torch.randn_like(x)
    gate = torch.randn_like(w)
    with ck.use_backend("cuda"), patch.object(cuda._C, "rms_gated_residual") as native:
        out = ck.rms_gated_residual(x, w, residual, gate)
        native.assert_not_called()
    torch.testing.assert_close(out, reference(x, w, residual, gate), atol=0, rtol=0)
