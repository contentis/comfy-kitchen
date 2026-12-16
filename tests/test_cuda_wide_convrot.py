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


@pytest.mark.parametrize("m,k", [(1, 16640), (16, 28672), (513, 32768), (128, 53248), (64, 65536)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_wide_cluster_matches_staged(m, k, dtype, seed, cuda_available):
    if not cuda_backend_available() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("CUDA thread block clusters required")
    x = torch.randn((m, k), device="cuda", dtype=dtype)
    if m > 1:
        x[0].zero_()
    x[-1, -1] = 100
    expected = cuda.quantize_int8_convrot_staged(x, 256)
    q, scales = map(torch.empty_like, expected)
    launched = cuda._C.quantize_int8_convrot_wide(
        cuda._wrap_for_dlpack(x), cuda._wrap_for_dlpack(q), cuda._wrap_for_dlpack(scales),
        torch.cuda.current_stream().cuda_stream,
    )
    if not launched:
        pytest.skip("cluster launch unsupported by this build or device")
    torch.testing.assert_close((q, scales), expected, atol=0, rtol=0)


def test_wide_staged_fallback(seed, cuda_available):
    m, k = 1, 65792
    if not cuda_backend_available():
        pytest.skip("compiled CUDA backend required")
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    with patch.object(cuda._C, "quantize_int8_convrot_wide", side_effect=AssertionError("unexpected cluster")):
        actual = cuda._quantize_wide_convrot(x)
    torch.testing.assert_close(actual, cuda.quantize_int8_convrot_staged(x, 256), atol=0, rtol=0)


@pytest.mark.parametrize("sm,l2", [(48, 24), (188, 128)])
def test_wide_dispatch_policy(monkeypatch, sm, l2):
    monkeypatch.setattr(cuda, "_cuda_device_capability", lambda _: (12, 0))
    monkeypatch.setattr(cuda, "_cuda_device_multiprocessor_count", lambda _: sm)
    monkeypatch.setattr(cuda, "_cuda_device_l2_bytes", lambda _: l2 << 20)
    assert cuda._use_wide_convrot_cluster(1, 32768, 0)
    assert cuda._use_wide_convrot_cluster(4128, 32768, 0)
    assert cuda._use_wide_convrot_cluster(1024, 16640, 0) == (l2 == 24)
    assert not cuda._use_wide_convrot_cluster(128, 16640, 0)
    assert not cuda._use_wide_convrot_cluster(1, 65792, 0)
    monkeypatch.setattr(cuda, "_cuda_device_capability", lambda _: (8, 9))
    assert not cuda._use_wide_convrot_cluster(1, 32768, 0)


@pytest.mark.parametrize("k", [16640, 65536, 65792])
def test_wide_graph_replay_uses_current_input(k, seed):
    if not cuda_backend_available():
        pytest.skip("compiled CUDA backend required")
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        x = torch.zeros(3, k, device="cuda", dtype=torch.bfloat16)
        cuda._quantize_wide_convrot(x)
        with torch.cuda.graph(graph, stream=stream):
            actual = cuda._quantize_wide_convrot(x)
        for _ in range(2):
            x.normal_()
            graph.replay()
            expected = cuda.quantize_int8_convrot_staged(x, 256)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
