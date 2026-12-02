import torch

from ..constants import DEFAULT_RANK, HEAD_DIM, QK_ROW_BYTES, QK_SCALE_ATOMS, key_tiles
from .geometry import RECORD_BYTES, STAGE, launch_plan


def run(fn, inputs, rows, rotation, out, sms):
    q = inputs[0]
    b, s, h, _ = q.shape
    tiles = key_tiles(s)
    bh = b * h
    scales = QK_SCALE_ATOMS * 512
    plan = launch_plan(b, s, h, sms)
    spare, qk_ctas, _, _, _, split, _, _ = plan

    scratch = q.new_empty((max(16, split * (RECORD_BYTES + 4)),), dtype=torch.uint8)
    if split:
        scratch[split * RECORD_BYTES :].zero_()
    fn(
        *inputs,
        rows,
        rotation,
        q.new_empty((b, s, h, QK_ROW_BYTES), dtype=torch.uint8),
        q.new_empty((b, h, tiles, QK_SCALE_ATOMS, 512), dtype=torch.uint8),
        q.new_empty((bh * tiles * STAGE,), dtype=torch.uint8),
        q.new_empty((1,), dtype=torch.float32),
        q.new_empty((1,), dtype=torch.float32),
        q.new_empty((bh * DEFAULT_RANK * HEAD_DIM,), dtype=torch.bfloat16),
        q.new_empty((spare,), dtype=torch.float32),
        q.new_empty((qk_ctas * 8,), dtype=torch.float32),
        q.new_empty((2 * bh * tiles * scales,), dtype=torch.bfloat16),
        q.new_zeros((4,), dtype=torch.int32),
        scratch,
        out,
        *plan,
    )
