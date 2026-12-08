# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch


def adaln_prep_modulation(t: torch.Tensor, x: torch.Tensor, n: int, d: int):
    # A returned row is reused for each contiguous group of output rows.
    if t.ndim <= x.ndim and t.size(-1) == d:
        broadcast = False
        aligned = (1,) * (x.ndim - t.ndim) + tuple(t.shape[:-1])
        for source, target in zip(aligned, x.shape[:-1]):
            if target == 1 and source == 1:
                continue
            if source == 1:
                broadcast = True
            elif source != target or broadcast:
                break
        else:
            rows = t.numel() // d
            if rows > 0 and n % rows == 0:
                return t.reshape(rows, d).contiguous(), n // rows
    return t.expand_as(x).reshape(n, d).contiguous(), 1
