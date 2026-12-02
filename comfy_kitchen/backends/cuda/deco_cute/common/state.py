# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The state object that the steps of a kernel body share."""

from types import SimpleNamespace


class State(SimpleNamespace):
    """The per-thread state of a kernel body that its steps share: addresses, typed views, trace-time constants and
    register tensors, by name."""
