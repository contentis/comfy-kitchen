import torch

from ..constants import DEFAULT_RANK, HEAD_DIM, QK_ROW_BYTES, QK_SCALE_ATOMS, key_tiles


def workspace(batch, sequence, heads):
    tiles = key_tiles(sequence)
    sf_shape = (batch, heads, tiles, QK_SCALE_ATOMS, 512)
    qk_shape = (batch, sequence, heads, QK_ROW_BYTES)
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


def run(fn, inputs, rows, rotation, out, sms):
    q = inputs[0]
    batch, sequence, heads, _ = q.shape
    # Split the last partial persistent wave if each piece can cover four KV tiles.
    units = ((sequence + 255) // 256) * batch * heads
    tail = units % sms
    parts = max(1, min(sms // tail, key_tiles(sequence) // 4)) if tail else 1
    full = units - tail if parts > 1 else units
    slots = (units - full) * parts * 2
    scratch = q.new_empty((max(1, slots * (128 * 128 + 256 + 1)),), dtype=torch.float32)
    if slots:
        scratch[-slots:].zero_()
    buffers = (
        q.new_empty(shape, dtype=dtype) for shape, dtype in workspace(batch, sequence, heads)
    )
    fn(*inputs, rows, rotation, *buffers, out, scratch, full, parts, slots)
