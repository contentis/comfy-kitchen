import math

import torch

from .backends import cuda

if torch.version.hip:
    from .backends import hip
else:
    hip = None

_cuda_backend = cuda
_hip_backend = hip


def is_available(device: torch.device | None = None) -> bool:
    if (device is not None and device.type != "cuda") or not torch.cuda.is_available():
        return False
    if _hip_backend is not None:
        return _hip_backend.flash_attention_decode_is_available()
    return (_cuda_backend._EXT_AVAILABLE and hasattr(_cuda_backend._C, "flash_attention_decode")
            and torch.cuda.get_device_capability(device) >= (8, 0))


def _num_splits(batch_heads: int, kv_capacity: int, multiprocessors: int, block_n: int) -> int:
    blocks = math.ceil(kv_capacity / block_n)
    units = 2 * multiprocessors
    candidates = {}
    previous = None
    for splits in range(1, min(32, units, blocks) + 1):
        tiles = math.ceil(blocks / splits)
        work = batch_heads * splits / units
        candidates[splits] = work / math.ceil(work) if tiles != previous else 0
        previous = tiles
    threshold = 0.85 * max(candidates.values(), default=0)
    return next(s for s, efficiency in candidates.items() if efficiency >= threshold)


def _cuda_run(name, tensors, *options):
    stream = torch.cuda.current_stream(tensors[0].device).cuda_stream
    args = [_cuda_backend._wrap_for_dlpack(x) for x in tensors]
    getattr(_cuda_backend._C, name)(*args, *options, stream)


def _decode_buffers(q, splits, rows, partial_shape):
    lse = q.new_empty((rows,), dtype=torch.float32)
    if splits == 1:
        return lse, lse[:0], lse[:0]
    return lse, lse.new_empty(partial_shape), lse.new_empty((*partial_shape, q.size(-1)))


def flash_attention_decode(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                           kv_lengths: torch.Tensor) -> torch.Tensor:
    b, _, h, d = q.shape
    _, capacity, kh, _ = k.shape
    if not is_available(q.device):
        platform = ("the HIP extension on an AMD device with bf16 support (RDNA3 or newer)"
                    if _hip_backend is not None else "the CUDA extension on SM80 or newer")
        raise RuntimeError(f"flash_attention_decode requires {platform}")
    groups = h // kh
    query = q.reshape(b, kh, groups, d).permute(0, 2, 1, 3).reshape(b * groups, kh, d)
    result = torch.empty_like(query)
    block = {64: 256, 256: 64}.get(d, 128) if _hip_backend is None else 128
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    splits = _num_splits(b * kh, capacity, sms, block)
    args = (query, k, v, kv_lengths, result, *_decode_buffers(q, splits, b * h, (splits, b, kh, groups)))
    if _hip_backend is not None:
        _hip_backend.flash_decode(*args, splits)
    else:
        _cuda_run("flash_attention_decode", args, splits)
    return result.reshape(b, groups, kh, d).permute(0, 2, 1, 3).reshape(q.shape)


def flash_attention_decode_gqa_is_available(device: torch.device | int | None = None,
                                            dtype: torch.dtype = torch.bfloat16) -> bool:
    if dtype != torch.bfloat16:
        return False
    if isinstance(device, int):
        device = torch.device("cuda", device)
    if not is_available(device):
        return False
    if _hip_backend is not None:
        return _hip_backend.flash_attention_decode_gqa_is_available()
    return hasattr(_cuda_backend._C, "flash_attention_decode_gqa")


def _group_scores(q, k):
    batch, heads, rows, dim = q.shape
    kv_heads = k.size(1)
    query = q.float().reshape(batch, kv_heads, heads // kv_heads * rows, dim)
    scores = query @ k.float().transpose(-1, -2)
    return scores.reshape(batch, heads, rows, k.size(-2)) * dim ** -0.5


def _group_values(weights, v):
    b, heads, rows, _ = weights.shape
    kv_heads, dim = v.size(1), v.size(-1)
    grouped = weights.reshape(b, kv_heads, heads // kv_heads * rows, v.size(-2))
    return (grouped @ v.float()).reshape(b, heads, rows, dim)


def _flatten_output(result):
    return result.transpose(1, 2).flatten(2)


def _decode_gqa_torch(q, k, v, kv_lengths, causal):
    scores = _group_scores(q, k)
    rows, capacity = scores.shape[-2:]
    end = kv_lengths.long().clamp(0, capacity)[:, None, None, None]
    if causal:
        end = end + torch.arange(1 - rows, 1, device=q.device)[:, None]
    scores = scores.masked_fill(torch.arange(capacity, device=q.device) >= end, -torch.inf)
    lse = scores.logsumexp(-1)
    weights = (scores - torch.where(lse == -torch.inf, 0, lse)[..., None]).exp()
    return _flatten_output(_group_values(weights, v)).to(q.dtype), lse


def _hip_groups_per_pass(rows, dim):
    limit = 4 if dim == 256 else 8
    return min((rows & -rows) or limit, limit)


def flash_attention_decode_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                               kv_lengths: torch.Tensor, return_lse: bool = False,
                               causal: bool = True) -> torch.Tensor:
    b, h, s, d = q.shape
    if d != 256 or not flash_attention_decode_gqa_is_available(q.device, q.dtype):
        out, lse = _decode_gqa_torch(q, k, v, kv_lengths, causal)
    else:
        kh, capacity = k.shape[1:3]
        rows = b * h * s
        if _hip_backend is not None:
            head_rows = h // kh * s
            grid = b * kh * (head_rows // _hip_groups_per_pass(head_rows, d))
            block = 128
        else:
            grid, block = b * (kh if s == 1 else h), 64
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        splits = _num_splits(grid, capacity, sms, block)
        out = q.new_empty((b, s, h * d))
        lse, lsbuf, outbuf = _decode_buffers(q, splits, rows, (splits * rows,))
        args = (q, k, v, kv_lengths, out, lse, lsbuf, outbuf.flatten())
        if _hip_backend is None:
            _cuda_run("flash_attention_decode_gqa", args, splits, causal)
        else:
            _hip_backend.flash_decode_gqa(*args, splits, causal)
        lse = lse.view(b, h, s)
    return (out, lse) if return_lse else out


def flash_attention_decode_tree_merge(out: torch.Tensor, lse: torch.Tensor, q: torch.Tensor,
                                       k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor,
                                       merged: torch.Tensor) -> torch.Tensor:
    if q.size(-1) == 256 and flash_attention_decode_gqa_is_available(q.device, q.dtype):
        args = (out, lse, q, k, v, mask, merged)
        if _hip_backend is None:
            _cuda_run("flash_attention_decode_tree_merge", args)
        else:
            _hip_backend.flash_decode_tree_merge(*args)
        return merged

    scores = _group_scores(q, k)
    rows = q.size(2)
    visible = mask.view(rows, 1).bitwise_and(1 << torch.arange(rows, device=q.device))
    scores = scores.masked_fill(visible == 0, -torch.inf)
    pivot = torch.maximum(lse, scores.amax(dim=-1))
    prefix = (lse - pivot).exp()
    local = (scores - pivot[..., None]).exp()
    old = out.unflatten(-1, (q.size(1), q.size(-1))).transpose(1, 2).float()
    total = old * prefix[..., None] + _group_values(local, v)
    result = total / (prefix + local.sum(-1))[..., None]
    return merged.copy_(_flatten_output(result))


def flash_attention_decode_step_merge(out: torch.Tensor, lse: torch.Tensor, q: torch.Tensor,
                                       k: torch.Tensor, v: torch.Tensor,
                                       merged: torch.Tensor) -> torch.Tensor:
    bits = torch.arange(q.size(2), device=q.device, dtype=torch.int32)
    return flash_attention_decode_tree_merge(out, lse, q, k, v, (2 << bits) - 1, merged)
