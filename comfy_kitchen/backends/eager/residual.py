# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch.nn.functional import rms_norm


def rms_gated_residual(activation: torch.Tensor, norm_weight: torch.Tensor,
                       residual: torch.Tensor, gate: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return torch.add(residual, gate * rms_norm(activation, activation.shape[-1:], norm_weight, eps))
