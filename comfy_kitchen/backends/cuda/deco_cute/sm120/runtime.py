import torch

from ..constants import DEFAULT_RANK, HEAD_DIM, QK_ROW_BYTES, QK_SCALE_ATOMS, key_tiles
from .geometry import RECORD_BYTES, STAGE, launch_plan


def workspace(batch, sequence, heads, plan):
    tiles = key_tiles(sequence)
    bh = batch * heads
    spare, qk_ctas, _, _, _, split, _, _ = plan
    return (
        ((batch, sequence, heads, QK_ROW_BYTES), torch.uint8),
        ((batch, heads, tiles, QK_SCALE_ATOMS, 512), torch.uint8),
        ((bh * tiles * STAGE,), torch.uint8),
        ((1,), torch.float32),
        ((1,), torch.float32),
        ((bh * DEFAULT_RANK * HEAD_DIM,), torch.bfloat16),
        ((spare,), torch.float32),
        ((qk_ctas * 8,), torch.float32),
        ((2 * bh * tiles * QK_SCALE_ATOMS * 512,), torch.bfloat16),
        ((4,), torch.int32),
        ((max(16, split * (RECORD_BYTES + 4)),), torch.uint8),
    )


def run(fn, inputs, rows, rotation, out, sms):
    q = inputs[0]
    batch, sequence, heads, _ = q.shape
    plan = launch_plan(batch, sequence, heads, sms)
    buffers = [
        q.new_empty(shape, dtype=dtype) for shape, dtype in workspace(batch, sequence, heads, plan)
    ]
    done, scratch = buffers[-2:]
    done.zero_()
    split = plan[5]
    if split:
        scratch[split * RECORD_BYTES :].zero_()
    fn(*inputs, rows, rotation, *buffers, out, *plan)
