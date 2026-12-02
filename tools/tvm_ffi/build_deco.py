"""Export the SM103 DeCo host and kernels from a pinned, unmodified upstream source directory."""

import argparse
import hashlib
import os
import platform
import shutil
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

from export_module import export_module

# NVIDIA/TensorRT-LLM 6b529341af77f98e9c796510b03f0cdf7cf38128
SOURCE_HASH = "bd7e97a4e2a3e8e6e9c5006d3068e0466474d6d9942af219eca14266dac5ea88"


def stage_source(source, stage):
    digest = hashlib.sha256()
    for path in sorted(source.rglob("*.py")):
        digest.update(str(path.relative_to(source)).encode() + b"\0" + path.read_bytes() + b"\0")
    if digest.hexdigest() != SOURCE_HASH:
        raise ValueError("DeCo source differs from the pinned TensorRT-LLM revision")
    dest = stage / "deco_attention"
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns("__pycache__"))
    # The standalone build needs only the Python logger from TensorRT-LLM.
    runtime = dest / "runtime.py"
    runtime.write_text(
        runtime.read_text().replace(
            "from tensorrt_llm.logger import logger",
            "import logging\nlogger = logging.getLogger(__name__)",
        )
    )
    sys.path.insert(0, str(stage))


def build(source, root):
    if (sys.platform, platform.machine()) != ("linux", "x86_64"):
        raise ValueError("This provider builds Linux x86_64 SM103 modules")
    import torch

    # CuTe 4.8.1 queries device zero's shared-memory capacity for min_blocks_per_mp.
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 3):
        raise RuntimeError("Expose a B300 as CUDA device 0 to build this provider")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    for package, expected in (("nvidia-cutlass-dsl", "4.8.1"), ("apache-tvm-ffi", "0.1.16")):
        if version(package) != expected:
            raise ValueError(f"Expected {package}=={expected}")
    os.environ["CUTE_DSL_ARCH"] = "sm_103a"
    import cutlass
    import cutlass.cute as cute

    dest = root / f"linux-x86_64-sm103-{sms}"
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        stage_source(source, stage)
        from deco_host import make_host

        # All extents and outer strides are dynamic. Channels and the innermost stride are dense.
        def tensor(dtype, rank):
            return cute.runtime.make_fake_tensor(
                dtype,
                tuple(cute.sym_int() for _ in range(rank)),
                stride=(*[cute.sym_int() for _ in range(rank - 1)], 1),
                assumed_align=16,
            )

        bf, u8, fp32 = cutlass.BFloat16, cutlass.Uint8, cutlass.Float32
        args = [(bf, 4)] * 3 + [
            (cutlass.Int32, 1),
            (bf, 2),
            (u8, 4),
            (u8, 4),
            (u8, 5),
            (u8, 5),
            (fp32, 1),
            (cutlass.Float8E4M3FN, 4),
            (bf, 4),
            (fp32, 1),
            (fp32, 1),
            (fp32, 4),
            (bf, 5),
            (bf, 5),
            (bf, 4),
            (fp32, 1),
        ]
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        run = cute.compile(
            make_host(sms),
            *(tensor(*a) for a in args),
            *(cutlass.Int32(1) for _ in range(3)),
            stream,
            options="--enable-tvm-ffi",
        )
        export_module(run, "deco", dest / "deco_fp4_fp8_v1.so")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.output)
