# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by Comfy Kitchen.

from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.typing import Float32, Int32, Int64, Uint32
from cutlass.cutlass_dsl import T, dsl_user_op

# Per class of an operand or a result of asm: its register class in the constraint string and its IR type
_REGISTER = {Int32: "r", Uint32: "r", Float32: "f", Int64: "l"}
_IR_TYPE = {Int32: T.i32, Uint32: T.i32, Float32: T.f32, Int64: T.i64}


def _operand(dtype, x):
    return dtype, x, _REGISTER[dtype]


def i32(x):
    return _operand(Int32, x)


def u32(x):
    return _operand(Uint32, x)


def f32(x):
    return _operand(Float32, x)


def i64(x):
    return _operand(Int64, x)


def tied(index, x):
    """Return the operand x of asm (an i32, u32, f32 or i64 of a value) in the register of result `index`: the block
    updates that value in place."""
    dtype, value, _ = x
    return dtype, value, str(index)


def asm(text, operands=(), results=None, *, side_effects, loc=None, ip=None):
    """Emit inline PTX with results in $0 onward, followed by input operands.

    Pass None, one result type, or a list of types. A (type, constraint) pair
    overrides the default register constraint. Set side_effects for instructions
    the compiler must preserve, even when their outputs are unused.
    """
    several = isinstance(results, list)
    outs = results if several else [] if results is None else [results]
    outs = [r if isinstance(r, tuple) else (r, "=" + _REGISTER[r]) for r in outs]
    types = [_IR_TYPE[dtype]() for dtype, _ in outs]
    if several:
        ret = ir.Type.parse("!llvm.struct<(" + ",".join(str(t) for t in types) + ")>")
    else:
        ret = types[0] if types else None
    value = llvm.inline_asm(
        ret,
        [dtype(x).ir_value(loc=loc, ip=ip) for dtype, x, _ in operands],
        text,
        ",".join([c for _, c in outs] + [c for _, _, c in operands]),
        has_side_effects=side_effects,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    if several:
        return [
            dtype(llvm.extractvalue(t, value, [i], loc=loc, ip=ip))
            for i, ((dtype, _), t) in enumerate(zip(outs, types, strict=True))
        ]
    return outs[0][0](value) if outs else None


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
