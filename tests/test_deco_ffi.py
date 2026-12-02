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


@pytest.mark.parametrize(("b", "h", "s", "tagged"), [(1, 24, 12288, False), (2, 3, 9217, True)])
def test_b300_module(b, h, s, tagged):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    if _tvm_ffi.artifact("deco_fp4_fp8_v1", device) is None:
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
    q = torch.randn((1, 4, 4352, 128), device="cuda", dtype=torch.bfloat16)
    expected = functional.scaled_dot_product_attention(q, q, q)
    assert torch.equal(ck.deco_attention(q, q, q), expected)
