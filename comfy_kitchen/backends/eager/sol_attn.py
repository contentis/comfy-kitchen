# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from ...float_utils import ceil_div

BLOCK = 64
_LOG2E = 1.4426950408889634
_MAX_SCORE_BYTES = 4 * 2**30


def _normalize_key_bias(key_bias, batch, t, device):
    if key_bias.device != device:
        raise ValueError(f"sol_attn: key_bias must be on {device}, got {key_bias.device}")
    if key_bias.ndim == 4:
        if key_bias.shape[1:3] != (1, 1):
            raise ValueError("sol_attn: key_bias must be key-only; a mask varying over "
                f"heads or queries ({tuple(key_bias.shape)}) cannot be "
                "expressed by this op -- use a dense attention for those calls")
        key_bias = key_bias.flatten(1)
    if key_bias.ndim == 1:
        key_bias = key_bias[None]
    if key_bias.ndim != 2 or key_bias.size(-1) != t or key_bias.size(0) not in (1, batch):
        raise ValueError("sol_attn: key_bias must be (T,), (B, T) or (B, 1, 1, T), got "
                         f"{tuple(key_bias.shape)} for T={t}, B={batch}")
    if key_bias.dtype == torch.bool:
        key_bias = torch.where(key_bias, 0., -torch.inf)
    return key_bias.float()


def _block_lengths(t: int, n: int, device, block_len=None) -> torch.Tensor:
    lengths = (torch.full((n,), float(BLOCK), device=device) if block_len is None else
               block_len.to(device=device, dtype=torch.float32).clamp(1, BLOCK))
    remaining = t - (n - 1) * BLOCK
    if remaining < BLOCK:
        lengths[-1].clamp_max_(remaining)
    return lengths


def _sink_count(n, s0, s1):
    return max(0, min(s1, n) - min(s0, n))


def _valid_rows(t: int, lengths: torch.Tensor) -> torch.Tensor:
    block, offset = _token_offsets(t, lengths.device)
    return offset < lengths[block]


def _token_offsets(t, device):
    pos = torch.arange(t, device=device)
    return pos // BLOCK, pos % BLOCK


def coarse_output(qm, km, vm, scale):
    return ((qm @ km.transpose(-2, -1)) * scale).softmax(dim=-1) @ vm


def add_coarse_(out, oc, gate):
    b, t, h, d = out.shape
    blocks = oc.view(b, h, -1, d).transpose(1, 2)
    full, remainder = divmod(t, BLOCK)
    boundary = full * BLOCK
    gate = gate.contiguous()
    if full:
        out[:, :boundary].unflatten(1, (full, BLOCK)).addcmul_(
            gate[:, :boundary].unflatten(1, (full, BLOCK)), blocks[:, :full, None])
    if remainder:
        out[:, boundary:].addcmul_(gate[:, boundary:], blocks[:, full:full + 1])
    return out


def _topk_count(n: int, ratio: float) -> int:
    return max(0, min(n - 1, max(1, round(ratio * n))))


def _block_total(x, valid, n):
    masked = x * valid[None, :, None, None]
    trailing = n * BLOCK - x.size(1)
    if trailing:
        masked = torch.cat((masked, x.new_zeros((x.size(0), trailing, *x.shape[2:]))), dim=1)
    return masked.unflatten(1, (n, BLOCK)).sum(2)


def sol_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, tau: float = 1.0,
             scale: float | None = None, sink_blocks: list[int] | None = None,
             sink_q: list[int] | None = None, key_bias: torch.Tensor | None = None,
             topk_ratio: float = 0.0, tail: bool = True, block_len: torch.Tensor | None = None,
             coarse_gate: torch.Tensor | None = None, token_aug: int = 0) -> torch.Tensor:
    b, t, h, d = q.shape
    n = ceil_div(t, BLOCK)
    bytes_ = 4 * b * h * t * t
    if bytes_ > _MAX_SCORE_BYTES:
        raise RuntimeError(
            f"sol_attn: the eager reference is O(T^2) and would need "
            f"{bytes_ / 2**30:.1f} GiB for the score tensor at "
            f"(B={b}, H={h}, T={t}). It was selected because no fused backend "
            f"accepted these inputs -- the fused backends take bfloat16 or float16 "
            f"with head_dim 128, and got {q.dtype} on {q.device.type}."
        )

    scale = d ** -0.5 if scale is None else scale
    log2_scale = scale * _LOG2E
    k0, k1 = (sink_blocks or [0, 0])[:2]
    q0, q1 = (sink_q or [0, 0])[:2]
    lengths = _block_lengths(t, n, q.device, block_len)
    valid = _valid_rows(t, lengths)
    counts = lengths[None, :, None, None]

    qf, kf, vf = q.float(), k.float(), v.float()
    pooled_q = _block_total(qf, valid, n) / counts
    pooled_k = _block_total(kf, valid, n) / counts
    pooled_v = _block_total(vf, valid, n)
    center = pooled_k.mean(1, keepdim=True)
    centered = pooled_k - center
    qh = qf.transpose(1, 2)
    exact_scores = (qh @ (kf - center).permute(0, 2, 3, 1)) * log2_scale
    neg = torch.finfo(exact_scores.dtype).min
    if block_len is not None:
        exact_scores.masked_fill_(~valid, neg)
    if key_bias is not None:
        offset = _normalize_key_bias(key_bias, b, t, q.device) * _LOG2E
        exact_scores = exact_scores + offset[:, None, None]

    proxy = (qh @ centered.permute(0, 2, 3, 1)) * log2_scale
    if block_len is not None:
        proxy = proxy * valid[None, None, :, None]
    token_blocks, _ = _token_offsets(t, q.device)
    indices = token_blocks[None, None, :, None].expand(b, h, t, n)
    summaries = proxy.new_zeros((b, h, n, n)).scatter_add_(2, indices, proxy)
    summaries = summaries / lengths[None, None, :, None]
    if topk_ratio:
        ranked = summaries.clone()
        ranked[..., k0:k1] = -torch.inf
        keep = _topk_count(n - _sink_count(n, k0, k1), topk_ratio)
        routed = ranked >= ranked.topk(keep, dim=-1).values[..., -1:] if keep else ranked.new_zeros(ranked.shape, dtype=torch.bool)
    else:
        variance = (pooled_q.square() * centered.square().mean(1, keepdim=True)).sum(-1)
        threshold = tau * (variance * log2_scale * log2_scale + 1e-6).sqrt()
        routed = summaries > threshold.transpose(1, 2)[..., None]

    blocks = torch.arange(n, device=q.device)
    routed |= (blocks[:, None] - blocks).abs() <= 1
    routed |= (blocks >= k0) & (blocks < k1)
    routed |= ((blocks >= q0) & (blocks < q1))[:, None]
    routed_tokens = routed.index_select(2, token_blocks)
    exact_scores = exact_scores.masked_fill(~routed_tokens.index_select(3, token_blocks), neg)
    pool_scores = summaries.index_select(2, token_blocks)
    pool_scores = pool_scores.masked_fill(routed_tokens, neg) if tail else torch.full_like(pool_scores, neg)
    logits = torch.cat((exact_scores, pool_scores), dim=-1)
    p = (logits - logits.amax(-1, keepdim=True)).exp2().masked_fill_(logits <= neg, 0.)
    exact, pooled = p.split((t, n), dim=-1)
    num = exact @ vf.transpose(1, 2) + pooled @ pooled_v.transpose(1, 2)
    den = exact.sum(-1) + (pooled * lengths).sum(-1)
    out = (num / den.clamp_min(1e-30)[..., None]).transpose(1, 2).to(v.dtype).contiguous()
    if coarse_gate is not None:
        means = (pooled_q, pooled_k, pooled_v / counts)
        coarse = coarse_output(*(u.transpose(1, 2).reshape(b * h, n, d) for u in means), scale)
        add_coarse_(out, coarse, coarse_gate)
    return out
