"""Rank-32 DeCo self-attention using an optional ahead-of-time compiled CuTe DSL module."""

from functools import cache

import torch
from torch.nn.functional import scaled_dot_product_attention

from . import _tvm_ffi
from .allocation import allocation_context
from .constraints import ValidationResult
from .registry import registry

_MODULE = "deco_attention_v1"


@cache
def _sampling(device, n, tagged):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up DeCo with this sequence length and tag mode before capture")
    generator = torch.Generator(device="cpu").manual_seed(0)
    signs = 2 * torch.randint(2, (128, 1), generator=generator, device="cpu") - 1
    matrix = torch.ones(1, 1, device="cpu")
    for _ in range(7):
        pair = torch.cat((matrix, matrix), 1)
        matrix = torch.cat((pair, torch.cat((matrix, -matrix), 1)))
    rotation = (signs * matrix).to(device=device, dtype=torch.bfloat16)
    if tagged:
        mask = (1 << 30) - 1
        x = (torch.arange(n, device=device) + 0x9E3779B9) & mask
        x = ((x ^ (x >> 16)) * 0x85EBCA6B) & mask
        x = ((x ^ (x >> 13)) * 0xC2B2AE35) & mask
        table = (x ^ (x >> 16)).to(torch.int32)
    else:
        draw = torch.randperm(
            n, device=device, generator=torch.Generator(device=device).manual_seed(0)
        )
        table = draw[: max(64, n // 256)].to(torch.int32)
    # Publish immutable GPU tensors to every stream, including streams in capture.
    torch.cuda.current_stream(device).synchronize()
    return rotation, table


def _tagged_rows(tags, priority):
    n = priority.numel()
    count = max(64, n // 256)
    groups = torch.stack((tags == 0, tags > 0))
    ranked = torch.where(groups, priority, 1 << 30).topk(count, largest=False).indices
    video, other = groups.sum(-1, keepdim=True)
    take_video = torch.minimum(video, count - other.clamp(max=count // 2))
    total = take_video + torch.minimum(other, count - take_video)
    slot = torch.arange(count, device=tags.device) % total.clamp(min=1)
    index = torch.where(slot < take_video, slot, slot - take_video + count)
    return ranked.flatten().gather(0, index).masked_fill(total == 0, 0).int()


@torch.compiler.assume_constant_result
def _sm12x(device):
    return torch.cuda.get_device_capability(device) in ((12, 0), (12, 1))


def _buffers(q, b, s, h):
    # Argument order of the upstream preparation host. Its Q/K rows hold packed E2M1 bytes.
    tiles = (s + 127) // 128
    sf_shape = (b, h, tiles, 3, 512)

    def empty(shape, dtype):
        return q.new_empty(shape, dtype=dtype)

    return (
        empty((b, s, h, 128), torch.uint8),
        empty((b, s, h, 128), torch.uint8),
        empty(sf_shape, torch.uint8),
        empty(sf_shape, torch.uint8),
        empty((1,), torch.float32),
        empty((b, s, h, 128), torch.float8_e4m3fn),
        empty((b, h, tiles, 128), torch.bfloat16),
        empty((1,), torch.float32),
        empty((8,), torch.float32),
        empty((b, h, 32, 128), torch.float32),
        empty(sf_shape, torch.bfloat16),
        empty(sf_shape, torch.bfloat16),
    )


def _valid_inputs(q, k, v):
    return (
        q.is_cuda
        and q.device == k.device == v.device
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and all(t.layout == torch.strided and not t.is_nested for t in (q, k, v))
        and q.ndim == 4
        and q.shape == k.shape == v.shape
        and q.shape[3] == 128
        and q.shape[0] > 0
        and q.shape[1] > 0
        and q.shape[2] >= 64
        and q.numel() * 2 <= 2**31 - 1
    )


def _check_tags(q, token_tags):
    if token_tags is not None and (
        q.is_nested
        or q.ndim < 2
        or token_tags.is_nested
        or token_tags.layout != torch.strided
        or token_tags.device != q.device
        or token_tags.ndim not in (1, 2)
        or token_tags.shape[-1] != q.shape[-2]
        or (token_tags.ndim == 2 and token_tags.shape[0] != 1)
        or token_tags.dtype not in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
    ):
        raise ValueError("Expected one integer token tag per query position on the query device")


@torch.library.custom_op("comfy_kitchen::deco_attention", mutates_args=(), device_types="cuda")
def _deco(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, tags: torch.Tensor | None
) -> torch.Tensor:
    if not _valid_inputs(q, k, v):
        raise ValueError("Invalid BF16 BHND inputs for the DeCo module")
    _check_tags(q, tags)
    b, h, s, d = q.shape
    with torch.cuda.device(q.device), allocation_context():
        run = _tvm_ffi.function(_MODULE, "deco", q.device)
        if run is None:
            raise RuntimeError(f"No compatible DeCo artifact for {q.device}")
        rotation, table = _sampling(q.device, s, tags is not None)
        rows = table if tags is None else _tagged_rows(tags.reshape(-1), table)
        # The upstream scalar loads use dense BSHD addressing. An aligned BSHD view is zero-copy.
        inputs = []
        for x in (q, k, v):
            x = x.resolve_neg().transpose(1, 2).contiguous()
            address = x.data_ptr()
            if not address or address % 16:
                x = x.clone()
            inputs.append(x)
        out = q.new_empty((b, s, h, d))
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        if _sm12x(q.device):
            from .backends.cuda.deco_cute.sm120.runtime import run as run_sm12x

            run_sm12x(run, inputs, rows, rotation, out, sms)
            return out.transpose(1, 2)
        # Upstream splits the last partial persistent wave when there are at least four
        # KV tiles per piece. Only its arrival counters require initialization.
        units = ((s + 255) // 256) * b * h
        tail = units % sms
        parts = max(1, min(sms // tail, ((s + 127) // 128) // 4)) if tail else 1
        full = units - tail if parts > 1 else units
        slots = (units - full) * parts * 2
        scratch = q.new_empty((max(1, slots * (128 * 128 + 256 + 1)),), dtype=torch.float32)
        if slots:
            scratch[-slots:].zero_()
        run(*inputs, rows, rotation, *_buffers(q, b, s, h), out, scratch, full, parts, slots)
        return out.transpose(1, 2)


@_deco.register_fake
def _fake(q, k, v, tags):
    b, h, s, d = q.shape
    return q.new_empty((b, s, h, d)).transpose(1, 2)


def _module_support(kwargs):
    q, k, v = (kwargs.get(name) for name in ("q", "k", "v"))
    if q is None or k is None or v is None:
        return ValidationResult.fail("q/k/v", "requires three inputs")
    if (
        _valid_inputs(q, k, v)
        and kwargs.get("attn_mask") is None
        and not kwargs.get("dropout_p", 0.0)
        and (q.shape[2] >= 4096 if _sm12x(q.device) else q.shape[2] > 9216)
        and not kwargs.get("is_causal", False)
        and not kwargs.get("enable_gqa", False)
        and kwargs.get("scale") in (None, 128**-0.5, 1.0 / 128**0.5)
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)))
        and not any(torch.autograd.forward_ad.unpack_dual(t).tangent is not None for t in (q, k, v))
        and not (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != q.dtype)
        and _tvm_ffi.available(_MODULE, "deco", q.device)
    ):
        return ValidationResult.ok()
    return ValidationResult.fail(
        "q/k/v", "requires supported inference inputs and a compatible DeCo artifact"
    )


def _run_deco(q, k, v, token_tags=None, **options):
    return _deco(q, k, v, token_tags)


def _torch_deco(q, k, v, token_tags=None, **options):
    return scaled_dot_product_attention(q, k, v, **options)


def deco_attention(
    q,
    k,
    v,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
    token_tags=None,
):
    """SDPA for BHND inputs. Optional integer tags balance the basis sample across modalities."""
    _check_tags(q, token_tags)
    kwargs = {
        "q": q,
        "k": k,
        "v": v,
        "attn_mask": attn_mask,
        "dropout_p": dropout_p,
        "is_causal": is_causal,
        "scale": scale,
        "enable_gqa": enable_gqa,
        "token_tags": token_tags,
    }
    return registry.get_implementation("deco_attention", kwargs=kwargs)(**kwargs)
