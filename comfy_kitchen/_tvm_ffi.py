"""Load prebuilt TVM FFI functions. Kernel providers own their versioned ABI and variants."""

import os
import platform
import sys
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

import torch


@cache
def artifact(name, device):
    if device.type != "cuda" or torch.version.hip or not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(device)
    target = f"{sys.platform}-{platform.machine()}-sm{props.major}{props.minor}"
    root = os.environ.get("COMFY_KITCHEN_TVM_FFI_DIR")
    if root is None:
        root = Path(__file__).with_name("_kernels")
    for variant in (f"{target}-{props.multi_processor_count}", target):
        path = Path(root) / variant / f"{name}.so"
        if path.is_file() and find_spec("tvm_ffi"):
            return path
    return None


@torch.compiler.assume_constant_result
def available(name, device):
    # The artifact installation is fixed for the lifetime of a compiled PyTorch graph.
    return artifact(name, device) is not None


_modules = {}
_load_lock = Lock()


@cache
def function(path, symbol, device):
    if path is None:
        raise RuntimeError(f"No compatible TVM FFI module installed for {symbol} on {device}")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"Warm up {symbol} eagerly before CUDA graph capture")
    import tvm_ffi

    # Cache the module independently of its symbols and retain it through CUDA graph replay.
    key = path, device
    with _load_lock:
        if key not in _modules:
            _modules[key] = tvm_ffi.load_module(str(path))
        return getattr(_modules[key], symbol)
