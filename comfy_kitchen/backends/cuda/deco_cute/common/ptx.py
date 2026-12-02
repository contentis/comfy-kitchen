# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by Comfy Kitchen.

from cutlass.cute.typing import Uint32
from cutlass.cutlass_dsl import dsl_user_op

from comfy_kitchen.backends.cuda.cute.ptx import asm, f32


@dsl_user_op
def f32x8_to_e2m1x8(y, *, loc=None, ip=None):
    """Return a u32 word of four E2M1 code bytes from eight f32 (cvt.rn.satfinite.e2m1x2.f32 per pair: pair p in byte p,
    element 2 p in the low nibble); no side effects."""
    return asm(
        "{ .reg .b8 b0, b1, b2, b3;\n"
        " cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1;\n cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;\n"
        " cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5;\n cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7;\n"
        " mov.b32 $0, {b0, b1, b2, b3}; }",
        [f32(v) for v in y],
        Uint32,
        side_effects=False,
        loc=loc,
        ip=ip,
    )
