"""Compile and link ahead-of-time CuTe functions for the TVM FFI runtime."""

import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from importlib.metadata import version
from pathlib import Path


def host_tag():
    return sysconfig.get_platform().replace("-", "_").replace(".", "_").lower()


def export_cute(make_entry, *, cuda_arch, symbol, name, output, objects_only=False):
    """Compile a provider's host function and argument descriptors for one CUDA target."""
    if sys.platform != "linux":
        raise RuntimeError("The CuTe artifact builder currently supports Linux")
    for package, expected in (("nvidia-cutlass-dsl", "4.8.1"), ("apache-tvm-ffi", "0.1.16")):
        if version(package) != expected:
            raise ValueError(f"Expected {package}=={expected}")
    os.environ["CUTE_DSL_ARCH"] = cuda_arch
    import cutlass.cute as cute

    entry, args = make_entry()
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    compiled = cute.compile(entry, *args, stream, options="--enable-tvm-ffi")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        obj = Path(tmp) / f"{symbol}.{host_tag()}.o"
        compiled.export_to_c(str(obj), function_name=symbol)
        if objects_only:
            obj.replace(output / obj.name)
        else:
            link_module([obj], name, output)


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
