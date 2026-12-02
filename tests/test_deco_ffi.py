"""Public SDPA contract plus qualification of a locally built B300 module."""

import pytest
import torch
from torch.nn import functional

import comfy_kitchen as ck
from comfy_kitchen import _tvm_ffi


def test_fallback_and_tag_contract():
    q = torch.randn(1, 2, 17, 8, requires_grad=True)
    actual = ck.deco_attention(q, q, q, is_causal=True, scale=0.25)
    torch.testing.assert_close(
        actual, functional.scaled_dot_product_attention(q, q, q, is_causal=True, scale=0.25)
    )
    actual.sum().backward()
    assert q.grad is not None
    with pytest.raises(ValueError, match="token tag"):
        ck.deco_attention(q, q, q, token_tags=torch.zeros(16, dtype=torch.int32))


@pytest.mark.parametrize(
    ("b", "h", "s", "tagged"), [(1, 3, 4097, False), (1, 24, 12288, False), (2, 3, 9217, True)]
)
def test_deco_module(b, h, s, tagged):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    if s == 4097 and torch.cuda.get_device_capability(device)[0] != 12:
        pytest.skip("SM12x short-sequence route")
    if not _tvm_ffi.available("deco_attention_v1", "deco", device):
        pytest.skip("build the DeCo module first")
    with torch.inference_mode():
        q, k, v = [
            torch.randn((b, h, s, 128), device=device, dtype=torch.bfloat16) for _ in range(3)
        ]
        tags = torch.arange(s, device=device) % 3 - 1 if tagged else None

        def call():
            return ck.deco_attention(q, k, v, token_tags=tags)

        eager = call()
        assert eager.stride(1) == 128  # BSHD output viewed as BHND
        ref = functional.scaled_dot_product_attention(q[:, :, ::257].float(), k.float(), v.float())
        cos = functional.cosine_similarity(
            eager[:, :, ::257].float().flatten(), ref.flatten(), dim=0
        )
        assert torch.isfinite(eager).all() and cos > 0.95
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = call()
        if tagged:
            tags.neg_()
            tag_result = call()
            graph.replay()
            assert torch.equal(captured, tag_result)
            assert not torch.equal(tag_result, eager)
        q.neg_()
        expected = call()
        graph.replay()
        assert torch.equal(captured, expected)
        assert not torch.equal(expected, eager)

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            alternate = call()
        torch.cuda.current_stream(device).wait_stream(stream)
        assert torch.equal(alternate, expected)
        compiled = torch.compile(call, backend="eager", fullgraph=True)
        assert torch.equal(compiled(), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_short_sequence_routes_to_torch():
    q = torch.randn((1, 4, 2048, 128), device="cuda", dtype=torch.bfloat16)
    expected = functional.scaled_dot_product_attention(q, q, q)
    assert torch.equal(ck.deco_attention(q, q, q), expected)


@pytest.mark.parametrize(
    ("platform", "wheel_platform", "filename"),
    [
        ("linux", "linux-x86_64", "sample.linux_x86_64.so"),
        ("linux", "linux-aarch64", "sample.linux_aarch64.so"),
        ("win32", "win-amd64", "sample.win_amd64.dll"),
        ("win32", "win-arm64", "sample.win_arm64.dll"),
    ],
)
def test_artifact_filename(tmp_path, monkeypatch, platform, wheel_platform, filename):
    monkeypatch.setenv("COMFY_KITCHEN_TVM_FFI_DIR", str(tmp_path))
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(_tvm_ffi.sysconfig, "get_platform", lambda: wheel_platform)
    monkeypatch.setattr(_tvm_ffi.sys, "platform", platform)
    monkeypatch.setattr(_tvm_ffi, "find_spec", lambda _: True)
    path = tmp_path / filename
    path.touch()
    assert _tvm_ffi.artifact.__wrapped__("sample") == path
    assert _tvm_ffi.artifact.__wrapped__("missing") is None


def test_backend_controls():
    info = ck.list_backends()["cuda"]
    if not info["available"] or not torch.cuda.is_available():
        pytest.skip("optional backend unavailable")
    assert "tvm_ffi" not in ck.list_backends()
    device = torch.device("cuda", torch.cuda.current_device())
    if not _tvm_ffi.available("deco_attention_v1", "deco", device):
        pytest.skip("DeCo module required")
    q = torch.randn((1, 3, 9217, 128), device=device, dtype=torch.bfloat16)
    with ck.use_backend("eager"):
        expected = ck.deco_attention(q, q, q)
    assert "deco_attention" in info["capabilities"]
    with ck.use_backend("cuda"):
        accelerated = ck.deco_attention(q, q, q)
    assert not torch.equal(accelerated, expected)
    ck.disable_backend("cuda")
    assert torch.equal(ck.deco_attention(q, q, q), expected)


def test_symbol_selection(monkeypatch, tmp_path):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    device = torch.device("cuda:1")
    entries = {"forward_sm120": object(), "forward_sm120_84": object()}
    module = SimpleNamespace(
        implements_function=entries.__contains__, get_function=entries.__getitem__
    )
    loads = []

    def load(path):
        loads.append(path)
        return module

    path = tmp_path / "sample.so"
    monkeypatch.setattr(_tvm_ffi, "artifact", lambda name: path)
    monkeypatch.setattr(_tvm_ffi, "_modules", {})
    monkeypatch.setitem(sys.modules, "tvm_ffi", SimpleNamespace(load_module=load))
    monkeypatch.setattr(torch.cuda, "device", lambda selected: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda selected: SimpleNamespace(major=12, minor=0, multi_processor_count=84),
    )
    resolve = _tvm_ffi.function.__wrapped__
    assert resolve("sample", "forward", device) is entries.pop("forward_sm120_84")
    assert resolve("sample", "forward", device) is entries.pop("forward_sm120")
    assert resolve("sample", "forward", device) is None
    assert loads == [str(path)]
