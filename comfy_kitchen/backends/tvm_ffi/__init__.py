"""Optional prebuilt kernel providers using TVM FFI."""

import sys
from importlib.util import find_spec

import torch

from comfy_kitchen.constraints import FunctionConstraints
from comfy_kitchen.deco_attention import _module_support, _run_deco as deco_attention
from comfy_kitchen.registry import registry

__all__ = ["deco_attention"]

if torch.version.cuda and find_spec("tvm_ffi"):
    registry.register(
        "tvm_ffi",
        sys.modules[__name__],
        {
            "deco_attention": FunctionConstraints(
                default_devices=frozenset({"cuda"}), call_rules=(_module_support,)
            )
        },
    )
else:
    registry.mark_unavailable("tvm_ffi", "Requires CUDA PyTorch and the tvm-ffi extra")
