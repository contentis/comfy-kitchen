# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from torch import Tensor
from torch.nn import functional as F


def _modulate(norm, x, scale, shift, eps):
    return norm(x, (x.size(-1),), eps=eps) * (1 + scale) + shift


def adaln(x: Tensor, scale: Tensor, shift: Tensor, eps: float = 1e-6) -> Tensor:
    return _modulate(F.layer_norm, x, scale, shift, eps)


def rms_adaln(x: Tensor, scale: Tensor, shift: Tensor, eps: float = 1e-6) -> Tensor:
    return _modulate(F.rms_norm, x, scale, shift, eps)
