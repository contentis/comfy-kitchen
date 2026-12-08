# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

_FIXED_LUT = (
    -0.980602, -0.794529, -0.638165, -0.500986, -0.377321, -0.263187, -0.155210, -0.050720,
    0.052541, 0.156985, 0.265284, 0.379533, 0.502636, 0.638953, 0.794876, 0.980671,
)


def default_w4a8_codebook() -> torch.Tensor:
    return torch.tensor(_FIXED_LUT, dtype=torch.float32)


def _pack_codes(unsigned: torch.Tensor, bits: int) -> torch.Tensor:
    n, k = unsigned.shape
    pairs = unsigned.reshape(n, k // 2, 2)
    lower = ((pairs[..., 0] & 15) | ((pairs[..., 1] & 15) << 4)).to(torch.int8)
    if bits == 4:
        return lower
    upper_codes = (unsigned >> 4).reshape(n, k // 4, 4)
    a, b, c, d = (item & 3 for item in upper_codes.unbind(-1))
    upper = (a | b << 2 | c << 4 | d << 6).to(torch.int8)
    return torch.cat((lower, upper), dim=1)


def _unpack_codes(qdata: torch.Tensor, k: int, bits: int) -> torch.Tensor:
    bytes_ = qdata.view(torch.uint8).int()
    lower = bytes_[:, :k // 2]
    codes = torch.stack((lower & 15, lower >> 4), -1).flatten(1)
    if bits == 6:
        shifts = torch.arange(0, 8, 2, device=qdata.device, dtype=torch.int32)
        upper = (bytes_[:, k // 2:, None] >> shifts) & 3
        codes |= upper.flatten(1) << 4
    return codes


def w4a8_mma_record_bytes(bits: int) -> int:
    return 64 * bits + 32


def _mma_bits(packed_numel: int, n: int, k: int) -> int:
    for bits, ratio in ((4, 9), (6, 13)):
        if packed_numel == n * k * ratio // 16:
            return bits
    raise ValueError(f"MMA packed weight must be a contiguous int8 [{n * k * 9 // 16}] or [{n * k * 13 // 16}] tensor")


def _assemble(fragments, n, k):
    # The four fragments select the column half first and the output-row half second.
    tiles, records, _, lanes, _, values = fragments.shape
    fragments = fragments.reshape(tiles, records, 8, lanes, 2, 2, values)
    return fragments.permute(0, 5, 2, 1, 4, 3, 6).reshape(n, k)


def unpack_w4a8_mma_weight(packed: torch.Tensor, n: int, k: int,
                           scale_dtype: torch.dtype = torch.float8_e4m3fn) -> tuple[torch.Tensor, torch.Tensor]:
    if packed.ndim != 1 or packed.dtype != torch.int8 or not packed.is_contiguous():
        raise ValueError("MMA packed weight must be a contiguous 1D int8 tensor")
    if n % 16 or k % 256:
        raise ValueError("MMA packed weight requires N % 16 == 0 and K % 256 == 0")
    bits = _mma_bits(packed.numel(), n, k)
    tiles, rows = n // 16, k // 32
    records = packed.view(torch.uint8).reshape(tiles, rows, w4a8_mma_record_bytes(bits))
    split = bits * 64
    lower = records[..., :256]
    if bits == 4:
        codes = _assemble(lower.reshape(tiles, rows, 8, 4, 4, 2), n, k // 2).view(torch.int8)
    else:
        upper = records[..., 256:split]
        lane = torch.cat((lower.reshape(tiles, rows, 32, 8), upper.reshape(tiles, rows, 32, 4)), -1)
        low, middle, high = lane.reshape(tiles, rows, 8, 4, 4, 3).int().unbind(-1)
        word = low | (middle << 8) | (high << 16)
        shifts = torch.arange(0, 24, 6, device=packed.device, dtype=torch.int32)
        codes = _pack_codes(_assemble((word[..., None] >> shifts) & 63, n, k), bits)
    scales = _assemble(records[..., split:].reshape(tiles, rows, 8, 1, 4, 1), n, k // 16)
    return codes, scales.view(scale_dtype)
