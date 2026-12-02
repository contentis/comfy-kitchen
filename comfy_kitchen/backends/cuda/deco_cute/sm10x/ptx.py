# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by Comfy Kitchen.

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.typing import Float32, Int32, Int64
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental.primitives import (
    CTAGroup,
    ReductionKind,
    Tcgen05LdStShape,
    Tcgen05MMAKind,
    Tcgen05Wait,
    make_tmem_ptr,
    tcgen05_ld,
    tcgen05_ld_red,
    tcgen05_mma,
    tcgen05_st,
    tcgen05_wait,
)

from comfy_kitchen.backends.cuda.cute.ptx import asm, i32, i64, u32

from ..common.mem import sptr


def smem_desc_hi(sbo_bytes: int, layout: int) -> int:
    return ((sbo_bytes >> 4) & 0x3FFF) | (1 << 14) | (layout << 29)


def smem_desc_sw128(addr):
    return (
        Int64((addr >> 4) & 0x3FFF)
        | Int64(1 << 16)
        | Int64(64 << 32)
        | Int64(1 << 46)
        | Int64(2 << 61)
    )


def smem_desc_mn_sw128(addr):
    return (
        Int64((addr >> 4) & 0x3FFF)
        | Int64(64 << 16)
        | Int64(128 << 32)
        | Int64(1 << 46)
        | Int64(2 << 61)
    )


def idesc_bf16(m, n):
    return (1 << 4) | (1 << 7) | (1 << 10) | ((n >> 3) << 17) | ((m >> 4) << 24)


def idesc_tf32(m, n):
    return (1 << 4) | (2 << 7) | (2 << 10) | ((n >> 3) << 17) | ((m >> 4) << 24)


@dsl_user_op
def tc_mma_f8f6f4(d_addr, a_addr, b_desc, idesc, acc, collector: str, *, loc=None, ip=None):
    asm(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, $4, 0;\n"
        "  tcgen05.mma.cta_group::1.kind::f8f6f4.collector::a::"
        + collector
        + " [$0], [$1], $2, $3, p;\n"
        "}",
        [i32(d_addr), i32(a_addr), i64(b_desc), i32(idesc), i32(acc)],
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tc_mma_means(
    d_addr,
    smem,
    stage,
    a_off: int,
    b_off: int,
    a_desc: int,
    b_desc: int,
    idesc: int,
    *,
    loc=None,
    ip=None,
):
    """Issue the means MMA of the attention, D += A B, as tcgen05.mma.cta_group::1.kind::f16 from an elected lane.

    * D: the TMEM address d_addr. A: the K16 BF16 block sums at the shared address smem + a_off. B: the v_mean ring
      stage `stage` at smem + b_off + 4096 stage (4 KB stages).
    * a_desc, b_desc: the 64-bit shared-memory descriptors of A and B without the address field; the block builds the
      descriptors from them and the address (the low 14 bits take the address >> 4).
    """

    def desc(name, addr, const):
        return (
            f"  shr.u32 {name}lo, {addr}, 4;\n  and.b32 {name}lo, {name}lo, 16383;\n"
            f"  or.b32 {name}lo, {name}lo, {const & 0xFFFFFFFF};\n  mov.b32 {name}hi, {const >> 32};\n"
            f"  mov.b64 {name}, {{{name}lo, {name}hi}};\n"
        )

    asm(
        "{\n"
        "  .reg .pred e, acc;\n"
        "  .reg .b32 aaddr, baddr, " + ", ".join(f"{n}lo, {n}hi" for n in "ab") + ", id;\n"
        "  .reg .b64 a, b;\n"
        f"  add.u32 aaddr, $1, {a_off};\n"
        "  shl.b32 baddr, $2, 12;\n"
        "  add.u32 baddr, baddr, $1;\n"
        f"  add.u32 baddr, baddr, {b_off};\n"
        + desc("a", "aaddr", a_desc)
        + desc("b", "baddr", b_desc)
        + f"  mov.b32 id, {idesc};\n"
        "  mov.pred acc, -1;\n"
        "  elect.sync _|e, -1;\n"
        "  @e tcgen05.mma.cta_group::1.kind::f16 [$0], a, b, id, acc;\n"
        "}",
        [i32(d_addr), i32(smem), i32(stage)],
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_wait_bounded(addr, parity, *, loc=None, ip=None):
    """Wait for the phase of parity `parity` of the mbarrier at the shared address addr by mbarrier.try_wait probes;
    trap after 2^25 failed tries. The Q/K pass waits with it."""
    asm(
        "{\n .reg .pred p;\n .reg .u32 c;\n mov.u32 c, 0;\n LAB_WAIT:\n"
        " mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1;\n @p bra LAB_DONE;\n add.u32 c, c, 1;\n"
        " setp.lt.u32 p, c, 0x2000000;\n @p bra LAB_WAIT;\n trap;\n LAB_DONE:\n}",
        [i32(addr), i32(parity)],
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tc_commit_means(smem, stage, bar_off: int, *, loc=None, ip=None):
    """Issue tcgen05.commit from an elected lane on the v_mean ring's empty barrier at smem + bar_off + 8 stage."""
    asm(
        "{\n"
        "  .reg .pred e;\n"
        "  .reg .b32 bar;\n"
        "  shl.b32 bar, $1, 3;\n"
        "  add.u32 bar, bar, $0;\n"
        f"  add.u32 bar, bar, {bar_off};\n"
        "  elect.sync _|e, -1;\n"
        "  @e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [bar];\n"
        "}",
        [i32(smem), i32(stage)],
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def e2m1x8_to_f32x8(w, *, loc=None, ip=None):
    return asm(
        "{ .reg .b8 b0, b1, b2, b3; .reg .b32 h0, h1, h2, h3;\n"
        " .reg .f16 l0, u0, l1, u1, l2, u2, l3, u3;\n"
        " mov.b32 {b0, b1, b2, b3}, $8;\n"
        " cvt.rn.f16x2.e2m1x2 h0, b0;\n cvt.rn.f16x2.e2m1x2 h1, b1;\n"
        " cvt.rn.f16x2.e2m1x2 h2, b2;\n cvt.rn.f16x2.e2m1x2 h3, b3;\n"
        " mov.b32 {l0, u0}, h0;\n mov.b32 {l1, u1}, h1;\n mov.b32 {l2, u2}, h2;\n mov.b32 {l3, u3}, h3;\n"
        " cvt.f32.f16 $0, l0;\n cvt.f32.f16 $1, u0;\n cvt.f32.f16 $2, l1;\n cvt.f32.f16 $3, u1;\n"
        " cvt.f32.f16 $4, l2;\n cvt.f32.f16 $5, u2;\n cvt.f32.f16 $6, l3;\n cvt.f32.f16 $7, u3; }",
        [u32(w)],
        [Float32] * 8,
        side_effects=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def opaque_i32(x, *, loc=None, ip=None) -> Int32:
    return asm("mov.b32 $0, $1;", [i32(x)], Int32, side_effects=True, loc=loc, ip=ip)


@dsl_user_op
def ld_global_nc_f32(addr, *, loc=None, ip=None):
    return asm(
        "ld.global.nc.f32 $0, [$1];", [i64(addr)], Float32, side_effects=True, loc=loc, ip=ip
    )


def ld_tmem_f32(addr, n):
    values = tcgen05_ld(Tcgen05LdStShape.SHAPE_32X32B, make_tmem_ptr(addr, Float32), num=n)
    return [values[i] for i in range(n)]


def st_tmem_f32(addr, values):
    if len(values) == 1:
        data = Float32(values[0]).bitcast(Int32)
    else:
        data = cutlass.Vector.from_elements(tuple(values), Float32)
    tcgen05_st(Tcgen05LdStShape.SHAPE_32X32B, make_tmem_ptr(addr, Float32), data)


def ld_tmem_f32_x32_wait(addr):
    values = tcgen05_ld(Tcgen05LdStShape.SHAPE_32X32B, make_tmem_ptr(addr, Float32), num=32)
    tcgen05_wait(Tcgen05Wait.LOAD)
    return [values[i] for i in range(32)]


def st_tmem_16x32bx2_f32_x32_wait(addr, values):
    data = cutlass.Vector.from_elements(tuple(values), Float32)
    tcgen05_st(Tcgen05LdStShape.SHAPE_16X32BX2, make_tmem_ptr(addr, Float32), data, offset=32)
    tcgen05_wait(Tcgen05Wait.STORE)


def ld_tmem_16x32bx2_f32_x32_absmax_wait(addr, ld_red: bool):
    shape = Tcgen05LdStShape.SHAPE_16X32BX2
    halves, maxima = [], []
    if ld_red:
        for half in range(2):
            data, maximum = tcgen05_ld_red(
                shape,
                make_tmem_ptr(addr + 16 * half, Float32),
                ReductionKind.MAX,
                num=16,
                abs=True,
                offset=32,
            )
            data = cutlass.Vector(data, dtype=Float32)
            halves.append([data[i] for i in range(16)])
            maxima.append(Float32(maximum))
        tcgen05_wait(Tcgen05Wait.LOAD)
    else:
        for half in range(2):
            data = tcgen05_ld(shape, make_tmem_ptr(addr + 16 * half, Float32), num=16, offset=32)
            halves.append([data[i] for i in range(16)])
        tcgen05_wait(Tcgen05Wait.LOAD)
        for values in halves:
            tree = [cute.math.abs(value) for value in values]
            while len(tree) > 1:
                half = len(tree) // 2
                tree = [cute.arch.fmax(tree[i], tree[i + half]) for i in range(half)]
            maxima.append(tree[0])
    return halves[0] + halves[1], maxima[0], maxima[1]


def tc_mma(d_addr, a, b_desc, idesc, acc, kind: str, a_tmem: bool):
    with cute.arch.elect_one():
        tcgen05_mma(
            Tcgen05MMAKind(kind),
            CTAGroup.CTA_1,
            make_tmem_ptr(d_addr, Float32),
            make_tmem_ptr(a, Float32) if a_tmem else Int64(a),
            Int64(b_desc),
            Int32(idesc),
            Int32(acc) != 0,
        )


def tc_commit(addr):
    """Issue tcgen05.commit from an elected lane on the mbarrier at the shared address addr: an arrival on the
    mbarrier once the tcgen05 operations that thread issued before have completed."""
    with cute.arch.elect_one():
        tcgen05.commit(sptr(Int64, addr))
