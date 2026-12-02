"""Build-time adapter for the pinned TensorRT-LLM DeCo kernel sources."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from deco_attention.tcgen05.fp8pv import prep
from deco_attention.tcgen05.fp8pv.kernel import PingPongAttention


def make_host(sms):
    prepare = prep._make_host(32)
    attention = PingPongAttention(sms, 32, cluster_m=1, split=False, pdl=False)

    paired = PingPongAttention(sms, 32, cluster_m=2, split=False, pdl=False)
    split = PingPongAttention(sms, 32, cluster_m=1, split=True, pdl=False)

    @cute.jit
    def deco(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        rows: cute.Tensor,
        rot: cute.Tensor,
        q4: cute.Tensor,
        k4: cute.Tensor,
        qs: cute.Tensor,
        ks: cute.Tensor,
        score: cute.Tensor,
        v8: cute.Tensor,
        mean: cute.Tensor,
        vs: cute.Tensor,
        maxima: cute.Tensor,
        basis: cute.Tensor,
        qt: cute.Tensor,
        kt: cute.Tensor,
        out: cute.Tensor,
        scratch: cute.Tensor,
        full: Int32,
        parts: Int32,
        slots: Int32,
        stream: cuda.CUstream,
    ):
        b, s, h, _ = q.shape
        tiles = cute.ceil_div(s, 128)
        bh = b * h
        units = b * tiles
        pitch = h * 256
        count = rows.shape[0]
        prepare(
            q,
            k,
            v,
            rows,
            rot,
            q4,
            k4,
            qs,
            ks,
            score,
            v8,
            mean,
            vs,
            maxima,
            basis,
            qt,
            kt,
            s,
            h,
            pitch,
            pitch,
            pitch,
            count,
            cute.ceil_div(count, 256),
            bh,
            tiles,
            units,
            cutlass.min(4 * sms, units),
            cutlass.min(sms, 2 * bh * tiles),
            cutlass.min(4 * sms, bh * tiles),
            Int64(0),
            stream,
        )
        # The output buffer and all intermediates are freshly allocated and 256-byte aligned.
        ptrs = (
            cute.recast_ptr(q4.iterator, dtype=cutlass.Float4E2M1FN),
            cute.recast_ptr(k4.iterator, dtype=cutlass.Float4E2M1FN),
            cute.recast_ptr(qs.iterator, dtype=cutlass.Float8E4M3FN),
            cute.recast_ptr(ks.iterator, dtype=cutlass.Float8E4M3FN),
        )
        args = (
            ptrs,
            v8.iterator,
            mean.iterator,
            out.iterator,
            s,
            h,
            b,
            score.iterator.toint(),
            vs.iterator.toint(),
            full,
        )
        whole = (Int32(1), Int64(0), Int64(0), Int64(0), Int64(0), stream)
        if full > 0:
            if (
                (cute.ceil_div(s, 256) % 2 == 0)
                & (full % 2 == 0)
                & (cutlass.min(sms, full) % 2 == 0)
            ):
                paired(*args, *whole)
            else:
                attention(*args, *whole)
        if slots > 0:
            base = scratch.iterator.toint()
            ml = base + Int64(slots) * (128 * 128 * 4)
            flags = ml + Int64(slots) * (256 * 4)
            split(*args, parts, base, ml, flags, Int64(0), stream)

    return deco
