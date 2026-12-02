# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-sample valid prefix lengths: the kernels of the family read the caller's int32 lengths [B] in place."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

from ..common.mem import gptr, load_invariant


def valid_len(lens_addr, b, s, invariant=True):
    """Return the valid prefix length of batch element b, clamped to [0, s]: the int32 word b at the global address
    lens_addr. invariant: a load of data that no thread writes (load_invariant); without it, a load of its own here."""
    addr = Int64(lens_addr) + Int64(b) * Int64(4)
    n = load_invariant(Int32, addr) if invariant else cute.arch.load(gptr(Int32, addr), Int32)
    return cutlass.max(cutlass.min(n, Int32(s)), Int32(0))
