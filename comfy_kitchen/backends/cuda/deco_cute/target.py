# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CuTe compile targets and hardware traits for the in-tree DeCo kernels."""

import functools

from cutlass import Arch
from cutlass.cutlass_dsl import BaseDSL


_NAMES = {Arch.sm_100a: "sm_100", Arch.sm_103a: "sm_103"}


@functools.cache
def arch() -> Arch:
    target = BaseDSL._get_dsl().get_arch_enum()
    if target not in _NAMES:
        raise NotImplementedError(f"no in-tree DeCo kernels for {target}")
    return target


def arch_name() -> str:
    """Return the target's name without the feature suffix ("sm_100", "sm_103", "sm_107"); tcgen05 targets only."""
    return _NAMES[arch()]


def has_k96_fp4_mma() -> bool:
    return arch() == Arch.sm_103a


def has_tmem_ld_red() -> bool:
    return arch() == Arch.sm_103a


def has_redux_f32() -> bool:
    return arch() in _NAMES
