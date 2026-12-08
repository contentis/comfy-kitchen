# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch.nn.functional import rms_norm

from comfy_kitchen._rope_utils import check_rope_inplace, trim_rope_freqs


def apply_rope1(x: torch.Tensor, freqs_cis: torch.Tensor):
    freqs = trim_rope_freqs(x, freqs_cis)
    a, b = x.to(freqs.dtype).unflatten(-1, (-1, 2)).unbind(-1)
    return (freqs[..., 0] * a[..., None]).addcmul_(freqs[..., 1], b[..., None]).reshape_as(x).to(x.dtype)


def apply_rope(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
    return apply_rope1(xq, freqs_cis), apply_rope1(xk, freqs_cis)


def _write_rotation(fn, inputs, args, readonly):
    check_rope_inplace(*inputs, readonly=readonly)
    outputs = fn(*inputs, *args)
    if len(inputs) == 1:
        return inputs[0].copy_(outputs)
    for tensor, output in zip(inputs, outputs):
        tensor.copy_(output)
    return inputs


def apply_rope1_(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    return _write_rotation(apply_rope1, (x,), (freqs_cis,), (freqs_cis,))


def apply_rope_(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _write_rotation(apply_rope, (xq, xk), (freqs_cis,), (freqs_cis,))


def apply_rope_split_half1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    if freqs_cis.ndim == 2:
        freqs_cis = freqs_cis.unsqueeze(0)
    if torch.promote_types(x.dtype, freqs_cis.dtype) != freqs_cis.dtype:
        source = x.to(freqs_cis.dtype)
    else:
        source = x
    halves = source.unflatten(-1, (2, -1))
    diagonal = freqs_cis.diagonal(dim1=-2, dim2=-1).transpose(-1, -2)
    result = halves * diagonal
    for target, other in ((0, 1), (1, 0)):
        result[..., target, :].addcmul_(halves[..., other, :], freqs_cis[..., target, other])
    return result.reshape_as(x).to(x.dtype)


def apply_rope_split_half(xq: torch.Tensor, xk: torch.Tensor,
                          freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return apply_rope_split_half1(xq, freqs_cis), apply_rope_split_half1(xk, freqs_cis)


def apply_rope_split_half1_(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    return _write_rotation(apply_rope_split_half1, (x,), (freqs_cis,), (freqs_cis,))


def apply_rope_split_half_(xq: torch.Tensor, xk: torch.Tensor,
                           freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _write_rotation(apply_rope_split_half, (xq, xk), (freqs_cis,), (freqs_cis,))


def _rms_rope1(x, freqs_cis, scale, epsilon, *, split_half, rot_dim=0):
    norm = rms_norm(x, x.shape[-1:], scale, epsilon)
    rotate = apply_rope_split_half1 if split_half else apply_rope1
    if rot_dim and rot_dim != x.size(-1):
        return torch.cat((rotate(norm[..., :rot_dim], freqs_cis), norm[..., rot_dim:]), dim=-1)
    return rotate(norm, freqs_cis)


def rms_rope1(x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor,
              epsilon: float = 1e-6) -> torch.Tensor:
    return _rms_rope1(x, freqs_cis, scale, epsilon, split_half=False)


def rms_rope(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor, q_scale: torch.Tensor,
             k_scale: torch.Tensor | None = None, epsilon: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    return (rms_rope1(q, freqs_cis, q_scale, epsilon),
            rms_rope1(k, freqs_cis, q_scale if k_scale is None else k_scale, epsilon))


def rms_rope_split_half1(x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor,
                         epsilon: float = 1e-6) -> torch.Tensor:
    return _rms_rope1(x, freqs_cis, scale, epsilon, split_half=True)


def rms_rope_split_half(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor,
                        q_scale: torch.Tensor, k_scale: torch.Tensor | None = None,
                        epsilon: float = 1e-6, rot_dim: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        _rms_rope1(q, freqs_cis, q_scale, epsilon, split_half=True, rot_dim=rot_dim),
        _rms_rope1(k, freqs_cis, q_scale if k_scale is None else k_scale, epsilon,
                   split_half=True, rot_dim=rot_dim),
    )


def rms_rope1_(x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor,
               epsilon: float = 1e-6) -> torch.Tensor:
    return _write_rotation(rms_rope1, (x,), (freqs_cis, scale, epsilon), (freqs_cis, scale))


def rms_rope_(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor, q_scale: torch.Tensor,
              k_scale: torch.Tensor | None = None, epsilon: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    return _write_rotation(rms_rope, (q, k), (freqs_cis, q_scale, k_scale, epsilon),
                           (freqs_cis, q_scale, q_scale if k_scale is None else k_scale))


def rms_rope_split_half1_(x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor,
                          epsilon: float = 1e-6) -> torch.Tensor:
    return _write_rotation(rms_rope_split_half1, (x,), (freqs_cis, scale, epsilon), (freqs_cis, scale))


def rms_rope_split_half_(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor,
                         q_scale: torch.Tensor, k_scale: torch.Tensor | None = None,
                         epsilon: float = 1e-6, rot_dim: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    return _write_rotation(rms_rope_split_half, (q, k), (freqs_cis, q_scale, k_scale, epsilon, rot_dim),
                           (freqs_cis, q_scale, q_scale if k_scale is None else k_scale))
