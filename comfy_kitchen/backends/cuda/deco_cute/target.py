# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by Comfy Kitchen.

"""CuTe compile targets and hardware traits for the in-tree DeCo kernels."""

import functools

from cutlass import Arch
from cutlass.cutlass_dsl import BaseDSL


_NAMES = {Arch.sm_100a: "sm_100", Arch.sm_103a: "sm_103"}


@functools.cache
def arch() -> Arch:
    target = BaseDSL._get_dsl().get_arch_enum()
    if target not in _NAMES and target not in (Arch.sm_120a, Arch.sm_121a):
        raise NotImplementedError(f"no in-tree DeCo kernels for {target}")
    return target


def arch_name() -> str:
    """Return the tcgen05 target name without its feature suffix."""
    return _NAMES[arch()]


def has_k96_fp4_mma() -> bool:
    return arch() == Arch.sm_103a


def has_tmem_ld_red() -> bool:
    return arch() == Arch.sm_103a


def has_redux_f32() -> bool:
    return arch() in _NAMES
