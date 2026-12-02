"""Export the DeCo host and kernels from Comfy Kitchen source."""

import argparse
from pathlib import Path

from comfy_kitchen._build.tvm_ffi import export_cute


def _make_entry(sms, sm12x):
    import cutlass
    import cutlass.cute as cute
    import torch

    dtype_map = {
        torch.bfloat16: cutlass.BFloat16,
        torch.uint8: cutlass.Uint8,
        torch.int32: cutlass.Int32,
        torch.float32: cutlass.Float32,
        torch.float8_e4m3fn: cutlass.Float8E4M3FN,
    }

    def descriptor(shape, dtype):
        rank = len(shape)
        return cute.runtime.make_fake_tensor(
            dtype_map[dtype],
            tuple(cute.sym_int() for _ in range(rank)),
            stride=(*[cute.sym_int() for _ in range(rank - 1)], 1),
            assumed_align=16,
        )

    # Only the rank and dtype of the workspace descriptors are static.
    b, s, h = 1, 128, 1
    tensor = ((b, s, h, 128), torch.bfloat16)
    inputs = (tensor,) * 3 + (((1,), torch.int32), ((128, 128), torch.bfloat16))
    if sm12x:
        from .sm120.geometry import launch_plan
        from .sm120.host import deco
        from .sm120.runtime import workspace

        plan = launch_plan(b, s, h, sms)
        buffers = (*workspace(b, s, h, plan), tensor)
        entry, scalar_count = deco, len(plan)
    else:
        from .host import make_host
        from .tcgen05.runtime import workspace

        buffers = (*workspace(b, s, h), tensor, ((1,), torch.float32))
        entry, scalar_count = make_host(sms), 3

    args = [descriptor(shape, dtype) for shape, dtype in (*inputs, *buffers)]
    args.extend(cutlass.Int32(1) for _ in range(scalar_count))
    return entry, args


def build(root, objects_only):
    import torch

    # CuTe 4.8.1 queries device zero's shared-memory capacity during tracing.
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Expose an SM100, SM103, SM120, or SM121 GPU as CUDA device 0 to build this provider"
        )
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor) not in ((10, 0), (10, 3), (12, 0), (12, 1)):
        raise RuntimeError(
            "Expose an SM100, SM103, SM120, or SM121 GPU as CUDA device 0 to build this provider"
        )
    sms = props.multi_processor_count
    arch = f"{props.major}{props.minor}"
    sm12x = props.major == 12
    symbol = f"deco_sm{arch}" if sm12x else f"deco_sm{arch}_{sms}"
    export_cute(
        lambda: _make_entry(sms, sm12x),
        cuda_arch=f"sm_{arch}a",
        symbol=symbol,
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
