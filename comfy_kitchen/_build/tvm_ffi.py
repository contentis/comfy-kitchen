"""Link CuTe TVM FFI host objects for multiple GPU targets into one Linux library."""

import argparse
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path


def host_tag():
    return sysconfig.get_platform().replace("-", "_").replace(".", "_").lower()


def link_module(objects, name, output):
    from cutlass.cute.runtime import find_runtime_libraries

    if sys.platform != "linux":
        raise RuntimeError("The CuTe artifact linker currently supports Linux ELF objects")
    tag = host_tag()
    if not objects or any(not obj.name.endswith(f".{tag}.o") for obj in objects):
        raise ValueError(f"Expected objects built for {tag}")
    output.mkdir(parents=True, exist_ok=True)
    libs = [Path(p) for p in find_runtime_libraries(enable_tvm_ffi=True)]
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        lib = stage / f"{name}.{tag}.so"
        subprocess.run(
            ["cc", "-shared", "-Wl,-z,defs,-rpath,$ORIGIN/lib", "-o", lib, *objects, *libs],
            check=True,
        )
        runtime = next(p for p in libs if p.name == "libcute_dsl_runtime.so")
        runtime_dir = output / "lib"
        runtime_dir.mkdir(exist_ok=True)
        shutil.copy2(runtime, stage / runtime.name)
        (stage / runtime.name).replace(runtime_dir / runtime.name)
        lib.replace(output / lib.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("objects", type=Path, nargs="+")
    args = parser.parse_args()
    link_module(args.objects, args.name, args.output)
