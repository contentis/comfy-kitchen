# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by Comfy Kitchen.

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass.cute.typing import Int32
from cutlass.cutlass_dsl import extract_mlir_values, new_from_mlir_values
from cutlass.utils.static_persistent_tile_scheduler import WorkTileInfo

# Split work tile fields after (m_block, 0, (h, b)).
KV_BEGIN, KV_TILES, PART, NPARTS, SLOT_BASE = range(3, 8)


def thread_group(size: int):
    return pipeline.CooperativeGroup(pipeline.Agent.Thread, size)


class TileSchedParams:
    def __init__(self, problem_shape_mhb, n_full):
        self.problem_shape_mhb = problem_shape_mhb
        self.n_full = n_full

    def _objs(self):
        """The fields in the order the constructor takes them."""
        return [self.problem_shape_mhb, self.n_full]

    def __extract_mlir_values__(self):
        values, self._values_pos = [], []
        for obj in self._objs():
            obj_values = extract_mlir_values(obj)
            values += obj_values
            self._values_pos.append(len(obj_values))
        return values

    def __new_from_mlir_values__(self, values):
        obj_list = []
        for obj, n_items in zip(self._objs(), self._values_pos):
            obj_list.append(new_from_mlir_values(obj, values[:n_items]))
            values = values[n_items:]
        return type(self)(*obj_list)


class TileScheduler:
    def __init__(self, params, current_work_linear_idx, grid_shape):
        self._params = params
        self._grid_shape = grid_shape
        self._current_work_linear_idx = current_work_linear_idx
        self._problem_shape_mhb = cute.make_layout(params.problem_shape_mhb)
        self._num_blocks = self._block_count(params)
        self.num_persistent_sm = cute.size(grid_shape)

    def _block_count(self, params):
        """The work items of the launch."""
        return params.n_full

    def get_current_work(self):
        is_valid = self._current_work_linear_idx < self._num_blocks
        blk_coord = self._problem_shape_mhb.get_hier_coord(self._current_work_linear_idx)
        # (m_block, 0, ((h_r=0, h), b))
        cur_tile_coord = (blk_coord[0], 0, (blk_coord[1], blk_coord[2]))
        return WorkTileInfo(cur_tile_coord, is_valid)

    def advance_to_next_work(self):
        self._current_work_linear_idx += self.num_persistent_sm

    def __extract_mlir_values__(self):
        return extract_mlir_values(self._current_work_linear_idx)

    def __new_from_mlir_values__(self, values):
        """This scheduler at another work position."""
        assert len(values) == 1
        idx = new_from_mlir_values(self._current_work_linear_idx, values)
        return type(self)(self._params, idx, self._grid_shape)


class SplitTileSchedParams(TileSchedParams):
    """Work items: n_full whole (Q-block pair, head, batch) units, then the tail units, each in n_parts KV ranges."""

    def __init__(self, problem_shape_mhb, n_full, n_parts, n_kv):
        super().__init__(problem_shape_mhb, n_full)
        self.n_parts = n_parts
        self.n_kv = n_kv

    def _objs(self):
        return [self.problem_shape_mhb, self.n_full, self.n_parts, self.n_kv]


class SplitTileScheduler(TileScheduler):
    def _block_count(self, params):
        """The whole units, then n_parts KV pieces of each remaining unit."""
        num_units = cute.size(self._problem_shape_mhb)
        return params.n_full + (num_units - params.n_full) * params.n_parts

    def get_current_work(self):
        idx = Int32(self._current_work_linear_idx)
        is_valid = idx < self._num_blocks
        n_full = Int32(self._params.n_full)
        n_parts = Int32(self._params.n_parts)
        n_kv = Int32(self._params.n_kv)
        is_split = idx >= n_full
        rel = cutlass.select_(is_split, idx - n_full, Int32(0))
        r = rel // n_parts
        part = cutlass.select_(is_split, rel - r * n_parts, Int32(0))
        nparts = cutlass.select_(is_split, n_parts, Int32(1))
        unit = cutlass.select_(is_split, n_full + r, idx)
        kv_begin = (part * n_kv) // nparts
        kv_end = ((part + 1) * n_kv) // nparts
        slot_base = r * n_parts
        blk_coord = self._problem_shape_mhb.get_hier_coord(unit)
        cur_tile_coord = (
            blk_coord[0],
            0,
            (blk_coord[1], blk_coord[2]),
            kv_begin,
            kv_end - kv_begin,
            part,
            nparts,
            slot_base,
        )
        return WorkTileInfo(cur_tile_coord, is_valid)
