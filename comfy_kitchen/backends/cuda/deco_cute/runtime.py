import torch

from .constants import DEFAULT_RANK, HEAD_DIM, QK_ROW_BYTES, QK_SCALE_ATOMS, key_tiles
from .sm120.geometry import RECORD_BYTES, STAGE, launch_plan


def workspace(batch, sequence, heads, plan=None):
    tiles = key_tiles(sequence)
    sf_shape = (batch, heads, tiles, QK_SCALE_ATOMS, 512)
    qk_shape = (batch, sequence, heads, QK_ROW_BYTES)
    if plan is not None:
        bh = batch * heads
        spare, qk_ctas, _, _, _, split, _, _ = plan
        return (
            (qk_shape, torch.uint8),
            (sf_shape, torch.uint8),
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
    return (
        (qk_shape, torch.uint8),
        (qk_shape, torch.uint8),
        (sf_shape, torch.uint8),
        (sf_shape, torch.uint8),
        ((1,), torch.float32),
        ((batch, sequence, heads, HEAD_DIM), torch.float8_e4m3fn),
        ((batch, heads, tiles, HEAD_DIM), torch.bfloat16),
        ((1,), torch.float32),
        ((8,), torch.float32),
        ((batch, heads, DEFAULT_RANK, HEAD_DIM), torch.float32),
        (sf_shape, torch.bfloat16),
        (sf_shape, torch.bfloat16),
    )


def run(fn, inputs, rows, rotation, out, sms, sm12x):
    q = inputs[0]
    batch, sequence, heads, _ = q.shape
    if sm12x:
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
        return

    # Split the last partial persistent wave if each piece can cover four KV tiles.
    units = ((sequence + 255) // 256) * batch * heads
    tail = units % sms
    parts = max(1, min(sms // tail, key_tiles(sequence) // 4)) if tail else 1
    full = units - tail if parts > 1 else units
    slots = (units - full) * parts * 2
    scratch = q.new_empty((max(1, slots * (128 * 128 + 256 + 1)),), dtype=torch.float32)
    if slots:
        scratch[-slots:].zero_()
    buffers = (q.new_empty(shape, dtype=dtype) for shape, dtype in workspace(batch, sequence, heads))
    fn(*inputs, rows, rotation, *buffers, out, scratch, full, parts, slots)
