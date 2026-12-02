"""Export a CuTe DSL function for CK's Linux TVM FFI runtime."""

import shutil
import subprocess
import tempfile
from pathlib import Path


def export_module(compiled, symbol, destination):
    from cutlass.cute.runtime import find_runtime_libraries

    libs = [Path(p) for p in find_runtime_libraries(enable_tvm_ffi=True)]
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)
        obj = stage / "kernel.o"
        lib = stage / destination.name
        compiled.export_to_c(str(obj), function_name=symbol)
        subprocess.run(
            ["cc", "-shared", "-Wl,-rpath,$ORIGIN/../lib", "-o", lib, obj, *libs], check=True
        )
        # One CuTe runtime per bundle. TVM FFI supplies libtvm_ffi.so from its wheel.
        runtime = next(p for p in libs if p.name == "libcute_dsl_runtime.so")
        runtime_dir = destination.parent.parent / "lib"
        runtime_dir.mkdir(exist_ok=True)
        shutil.copy2(runtime, stage / runtime.name)
        (stage / runtime.name).replace(runtime_dir / runtime.name)
        lib.replace(destination)
