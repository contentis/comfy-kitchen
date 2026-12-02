"""Export the SM100/SM103 DeCo host and kernels from Comfy Kitchen source."""

import argparse
from pathlib import Path

from comfy_kitchen._build.tvm_ffi import export_cute


def _make_entry(sms):
    import cutlass
    import cutlass.cute as cute

    from .host import make_host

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
    return make_host(sms), [*(tensor(*arg) for arg in args), *([cutlass.Int32(1)] * 3)]


def build(root, objects_only):
    import torch

    # CuTe 4.8.1 queries device zero's shared-memory capacity during tracing.
    if not torch.cuda.is_available():
        raise RuntimeError("Expose an SM100 or SM103 GPU as CUDA device 0 to build this provider")
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor) not in ((10, 0), (10, 3)):
        raise RuntimeError("Expose an SM100 or SM103 GPU as CUDA device 0 to build this provider")
    sms = props.multi_processor_count
    arch = f"{props.major}{props.minor}"
    export_cute(
        lambda: _make_entry(sms),
        cuda_arch=f"sm_{arch}a",
        symbol=f"deco_sm{arch}_{sms}",
        name="deco_attention_v1",
        output=root,
        objects_only=objects_only,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--objects-only",
        action="store_true",
        help="Export one relocatable object for a later multi-target link",
    )
    args = parser.parse_args()
    build(args.output, args.objects_only)
