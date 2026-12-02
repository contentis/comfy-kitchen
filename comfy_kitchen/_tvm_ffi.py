"""Private CUDA module loader. One host library can export multiple SM-specific entry points."""

import os
import sys
import sysconfig
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

import torch


@cache
def artifact(name):
    if sys.platform not in ("linux", "win32") or not torch.version.cuda:
        return None
    tag = sysconfig.get_platform().replace("-", "_").replace(".", "_").lower()
    suffix = "dll" if sys.platform == "win32" else "so"
    root = os.environ.get("COMFY_KITCHEN_TVM_FFI_DIR") or Path(__file__).with_name("_kernels")
    path = Path(root) / f"{name}.{tag}.{suffix}"
    return path if path.is_file() and find_spec("tvm_ffi") else None


_modules = {}
_load_lock = Lock()


@cache
def function(name, symbol, device):
    """Return a callable for the input tensor's indexed device, or None for a missing variant."""
    path = artifact(name)
    if path is None or device.type != "cuda":
        return None
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"Warm up {name} eagerly before CUDA graph capture")
        import tvm_ffi

        key = path, device
        with _load_lock:
            if key not in _modules:
                _modules[key] = tvm_ffi.load_module(str(path))
            module = _modules[key]
        props = torch.cuda.get_device_properties(device)
        base = f"{symbol}_sm{props.major}{props.minor}"
        for entry in (f"{base}_{props.multi_processor_count}", base):
            if module.implements_function(entry):
                return module.get_function(entry)
    return None


@torch.compiler.assume_constant_result
def available(name, symbol, device):
    return function(name, symbol, device) is not None
