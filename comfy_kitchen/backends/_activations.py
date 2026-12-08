# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch.nn import functional as F

# Codes are passed directly to the accelerator kernels.
INPUT_ACT_TO_CODE = {None: 0, "none": 0, "gelu_tanh": 1, "swiglu": 2, "rms_norm": 3, "situ": 4}


def input_act_code(input_act: str | None) -> int:
    if input_act not in INPUT_ACT_TO_CODE:
        names = sorted(set(INPUT_ACT_TO_CODE) - {None})
        raise ValueError(f"unsupported input_act: {input_act!r} (expected one of {names})")
    return INPUT_ACT_TO_CODE[input_act]


def input_act_width(input_act: str | None) -> int:
    return 1 + (input_act in ("swiglu", "situ"))


def apply_input_act(x: torch.Tensor, input_act: str | None,
                    act_weight: torch.Tensor | None = None, act_eps: float = 0.0) -> torch.Tensor:
    code = input_act_code(input_act)
    if code == 0:
        return x
    if code == 1:
        return F.gelu(x, approximate="tanh")
    if code == 3:
        if act_weight is None:
            raise ValueError("input_act 'rms_norm' requires act_weight")
        return F.rms_norm(x, (x.size(-1),), act_weight.to(x.dtype), act_eps)
    left, right = x.chunk(2, dim=-1)
    if code == 2:
        return F.silu(left).mul_(right)
    gate = (right / 4).tanh_().mul_(4).mul_(right.sigmoid())
    return (left / 25).tanh_().mul_(25).mul_(gate)


def apply_residual(out: torch.Tensor, residual: torch.Tensor | None,
                   residual_scale: torch.Tensor | None) -> torch.Tensor:
    if residual is None:
        return out
    if residual_scale is None:
        raise ValueError("residual requires residual_scale")
    return residual.to(out.dtype).addcmul(out, residual_scale.to(out.dtype))
