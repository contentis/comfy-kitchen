import weakref

import torch

from ...allocation import allocation_context
from ...constraints import sol_attn_common_call_rule
from ..eager.sol_attn import (
    _LOG2E, _block_lengths, _normalize_key_bias, _sink_count, _topk_count, _valid_rows, add_coarse_, coarse_output,
)
from . import _alloc, _native as _launch, _stream


def _check(device, sink_blocks, sink_q, topk_ratio, **kwargs):
    major, minor = torch.cuda.get_device_capability(device)
    if major < 8:
        raise RuntimeError(f"sol_attn: requires sm_80+ (cp.async, INT8 MMA); {device} is sm_{major}{minor}")
    result = sol_attn_common_call_rule(dict(kwargs, sink_blocks=sink_blocks, sink_q=sink_q, topk_ratio=topk_ratio))
    if not result.success:
        raise ValueError(f"sol_attn: {result.failed_param}: {result.failure_reason}")


def _sink(bounds):
    return (0, 0) if bounds is None else (int(bounds[0]), int(bounds[1]))


def _topk(q, qs, k, ratio, scale, sink):
    n = k.shape[1]
    count = _topk_count(n - _sink_count(n, *sink), ratio)
    if not count:
        return torch.full_like(qs, float("inf"))
    kscale = (k.abs().amax(-1, keepdim=True) / 127.0).clamp_min_(1e-12)
    k = (k / kscale).round_().clamp_(-127, 127)
    qs = (qs * (scale * _LOG2E)).unsqueeze(-1)
    ks = kscale.transpose(1, 2)
    result = torch.empty_like(qs.squeeze(-1), memory_format=torch.contiguous_format)
    # Bound the temporary score matrix independently of the number of heads.
    heads = max(1, (64 << 20) // (n * n * q.element_size()))
    for i in range(0, len(q), heads):
        part = slice(i, i + heads)
        scores = torch.bmm(q[part], k[part].transpose(1, 2)).mul_(qs[part]).mul_(ks[part])
        if sink[1] > sink[0]:
            scores[..., sink[0]:sink[1]] = -float("inf")
        result[part] = scores.topk(count, sorted=False).values.amin(-1)
    return (result - result.abs() * 1e-5).contiguous()


def _means(x, lengths, valid):
    b, t, h, d = x.shape
    blocks = []
    step = t if lengths is None else 8192
    for start in range(0, t, step):
        part = x[:, start:start + step]
        if valid is not None:
            part = part * valid[start:start + part.shape[1]].view(1, -1, 1, 1).to(x.dtype)
        r = part.shape[1] % 64
        full = part.shape[1] - r
        if full:
            sums = part[:, :full].reshape(b, full // 64, 64, h, d).sum(2, dtype=torch.float32)
            blocks.append(sums / 64.0 if lengths is None else sums)
        if r:
            tail = part[:, full:].sum(1, keepdim=True, dtype=torch.float32)
            blocks.append(tail / r if lengths is None else tail)
    means = torch.cat(blocks, dim=1)
    if lengths is not None:
        means = means / lengths.view(1, -1, 1, 1)
    return means.transpose(1, 2).reshape(b * h, -1, d)


def _view(ws, plan, slot, dtype, *shape):
    count = 1
    for size in shape:
        count *= size
    return ws.narrow(0, plan[slot], count * dtype.itemsize).view(dtype).view(shape)


def _k_stats(ws, plan, bh):
    return _view(ws, plan, "scratch", torch.float32, bh, plan["NPAD"], 128)[:, :plan["NTB"]]


def _coarse(out, ws, plan, lengths, scale, gate):
    b, _, h, d = out.shape
    padded, blocks = plan["NPAD"], plan["NTB"]
    qm = _view(ws, plan, "qmean", torch.float32, b * h, padded, d)[:, :blocks]
    vm = _view(ws, plan, "vcT", torch.bfloat16, b * h, d, padded)[..., :blocks]
    vm = vm.transpose(1, 2).float() / lengths.view(1, -1, 1)
    add_coarse_(out, coarse_output(qm, _k_stats(ws, plan, b * h), vm, scale), gate)


def _workspace(like, b, t, h, aug):
    plan = _launch("sol_attn_plan", b, t, h, token_aug=aug)
    return plan, _alloc(like, (plan["total"],), torch.uint8)


def _check_layout(name, tensor):
    if tensor.stride(-1) != 1:
        raise ValueError(f"sol_attn: {name} must have a contiguous last dim")
    misalignment = tensor.data_ptr() % 16
    if misalignment:
        raise ValueError(f"sol_attn: {name} must be 16-byte aligned (storage_offset "
                         f"{tensor.storage_offset()} leaves it at +{misalignment}); call .contiguous() on it")
    for dim, (size, stride) in enumerate(zip(tensor.shape[:3], tensor.stride()[:3])):
        if size > 1 and stride % 8:
            raise ValueError(f"sol_attn: {name} stride({dim}) = {stride} elements is not a multiple of 8, "
                             "so the 16-byte staging loads would be misaligned; call .contiguous() on it")


def sol_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, tau: float = 1.0,
             scale: float | None = None, sink_blocks: list[int] | None = None, sink_q: list[int] | None = None,
             key_bias: torch.Tensor | None = None, topk_ratio: float = 0.0, tail: bool = True,
             block_len: torch.Tensor | None = None, coarse_gate: torch.Tensor | None = None,
             token_aug: int = 0) -> torch.Tensor:
    b, t, h, d = q.shape
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"sol_attn: q/k/v must be bfloat16 or float16, got {q.dtype}")
    _check(q.device, sink_blocks, sink_q, topk_ratio, q=q, k=k, v=v, block_len=block_len, coarse_gate=coarse_gate)
    scale = d ** -0.5 if scale is None else float(scale)
    block_len = None if block_len is None else block_len.contiguous()
    lengths = _block_lengths(t, (t + 63) // 64, q.device, block_len)
    for name, value in (("q", q), ("k", k), ("v", v)):
        _check_layout(name, value)
    bias = None
    if key_bias is not None:
        bias = (_normalize_key_bias(key_bias, b, t, q.device) * _LOG2E).expand(b, t).contiguous()
    sink = _sink(sink_blocks)
    out = _alloc(q, q.shape)
    aug = int(token_aug)
    plan, ws = _workspace(q, b, t, h, aug)
    threshold = None
    if topk_ratio:
        valid = None if block_len is None else _valid_rows(t, lengths)
        divisors = None if block_len is None else lengths
        qm, km = (_means(x, divisors, valid) for x in (q, k))
        qs = (qm.abs().amax(-1, keepdim=True) / 127).clamp_min_(1e-8)
        q8 = (qm / qs).round_().clamp_(-127, 127)
        threshold = _topk(q8, qs.squeeze(-1), km - km.mean(1, keepdim=True), topk_ratio, scale, sink)
    _launch("sol_attn", q, k, v, out, ws, b, t, h, d, float(tau), scale, *sink, *_sink(sink_q),
            _stream(q), key_bias=bias, threshold=threshold, block_len=block_len, tail=bool(tail), token_aug=aug)
    if coarse_gate is not None:
        _coarse(out, ws, plan, lengths, scale, coarse_gate)
    return out


_frequencies = (None, None, None)


def _rope_coefficients(freqs, t, rot):
    global _frequencies
    source, shape, packed = _frequencies
    if source is not None and source() is freqs and shape == (t, rot):
        return packed
    matrices = freqs.reshape(-1, rot // 2, 2, 2)
    if len(matrices) != t:
        raise ValueError(f"sol_attn: rope_freqs covers {len(matrices)} tokens, T={t}")
    with allocation_context():
        packed = _alloc(freqs, (t, rot, 2), torch.float32)
    packed[:, :rot // 2] = matrices[..., 0, :]
    packed[:, rot // 2:, 0] = matrices[..., 1, 1]
    packed[:, rot // 2:, 1] = matrices[..., 1, 0]
    _frequencies = weakref.ref(freqs), (t, rot), packed
    return packed


def _vscale(absmax):
    return (absmax / 127.0 * 1.1).clamp_min(1e-8)


def sol_attn_chunked(qkv_chunks, t: int, h: int, rope_freqs: torch.Tensor,
                     qk_norm_weights: tuple[torch.Tensor, torch.Tensor], kmean: torch.Tensor | None = None,
                     vscale: torch.Tensor | None = None, tau: float = 1.0, topk_ratio: float = 0.0,
                     scale: float | None = None, sink_blocks: list[int] | None = None,
                     sink_q: list[int] | None = None, rope_eps: float = 1e-6, tail: bool = True,
                     block_len: torch.Tensor | None = None, coarse_gate: torch.Tensor | None = None, token_aug: int = 0):
    d = 128
    rot = 2 * rope_freqs.shape[-3]
    if rot % 8 or not 0 < rot <= d:
        raise ValueError(f"sol_attn_chunked: rot_dim must be a multiple of 8 in (0, {d}], got {rot}")
    coeffs = _rope_coefficients(rope_freqs, t, rot)
    dev = coeffs.device
    _check(dev, sink_blocks, sink_q, topk_ratio)
    scale = d ** -0.5 if scale is None else float(scale)
    groups = (t + 63) // 64
    shape = 1, t, h, d
    if block_len is not None:
        if block_len.dtype != torch.int32 or block_len.shape != (groups,):
            raise ValueError(f"sol_attn: block_len must be int32 of shape ({groups},), got "
                             f"{block_len.dtype} {tuple(block_len.shape)}")
        if block_len.device != dev:
            raise ValueError(f"sol_attn: block_len must be on {dev}, got {block_len.device}")
        block_len = block_len.contiguous()
    if coarse_gate is not None and (coarse_gate.shape != shape or coarse_gate.device != dev):
        raise ValueError(f"sol_attn: coarse_gate must be {shape} on {dev}, got "
                         f"{tuple(coarse_gate.shape)} on {coarse_gate.device}")
    lengths = _block_lengths(t, groups, dev, block_len)
    qw, kw = (value.to(device=dev, dtype=torch.bfloat16).contiguous() for value in qk_norm_weights)
    measure = kmean is None or vscale is None
    if callable(qkv_chunks):
        chunks = qkv_chunks
    else:
        source = list(qkv_chunks) if measure else qkv_chunks

        def chunks():
            return iter(source)

    aug = int(token_aug)
    plan, ws = _workspace(coeffs, 1, t, h, aug)
    stream = _stream(coeffs)
    width = 3 * h * d

    def produce(mean, scales):
        _launch("sol_producer_begin", ws, 1, t, h, stream, token_aug=aug)
        start = 0
        for chunk in chunks():
            rows = chunk.shape[-2]
            if rows and start % 64:
                raise ValueError("sol_attn_chunked: chunk starts must be 64-aligned")
            if chunk.shape[-1] != width or chunk.dtype != torch.bfloat16 or chunk.device != dev:
                raise ValueError(f"sol_attn_chunked: chunks must be [M, {width}] bfloat16 on {dev}, "
                                 f"got {tuple(chunk.shape)} {chunk.dtype} on {chunk.device}")
            if start + rows > t:
                raise ValueError(f"sol_attn_chunked: chunks cover {start + rows} tokens, T={t}")
            _launch("sol_producer_chunk", ws, chunk.contiguous(), coeffs, qw, kw, mean, scales,
                    float(rope_eps), rot, start, rows, 1, t, h, stream, block_len=block_len, token_aug=aug)
            start += rows
        if start != t:
            raise ValueError(f"sol_attn_chunked: chunks cover {start} tokens, T={t}")

    if measure:
        produce(torch.zeros((h, d), device=dev), torch.ones((h, d), device=dev))
        kmean = _k_stats(ws, plan, h).sum(1) / lengths.sum()
        vscale = _vscale(_view(ws, plan, "statsV", torch.float32, h, d).flatten())
    kmean = kmean.to(device=dev, dtype=torch.float32).contiguous()
    vscale = vscale.to(device=dev, dtype=torch.float32).clamp_min(1e-8).contiguous()
    produce(kmean, vscale)
    out = _alloc(coeffs, shape, torch.bfloat16)
    next_mean, absmax = (_alloc(coeffs, (h, d), torch.float32) for _ in range(2))
    sink = _sink(sink_blocks)
    threshold = None
    if topk_ratio:
        n = plan["NTB"]
        index = torch.arange(d, device="cpu")
        perm = (index & 96) + ((index & 12) << 1) + ((index & 16) >> 2) + (index & 3)
        q8 = _view(ws, plan, "cen8", torch.int8, h, n, d).float()[..., perm.to(dev)]
        qs = _view(ws, plan, "cens", torch.float32, h, n)
        k = _k_stats(ws, plan, h) / lengths.view(1, -1, 1)
        threshold = _topk(q8, qs, k - k.mean(1, keepdim=True), topk_ratio, scale, sink)
    _launch("sol_attn_core", ws, out, vscale, next_mean, absmax, 1, t, h, float(tau), scale,
            *sink, *_sink(sink_q), stream, threshold=threshold, block_len=block_len, tail=bool(tail), token_aug=aug)
    if coarse_gate is not None:
        _coarse(out, ws, plan, lengths, scale, coarse_gate)
    return out, next_mean, _vscale(absmax)
