import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass import Int32, Int64

from .geometry import NTHREADS, SK_OFF, SKSF_OFF, STAGE
from .nvfp4pv.kernel import SMEM_BYTES, attn_kernel
from .nvfp4pv.softmax import MIN_SCORE_LOG2
from .nvfp4pv.v_pass import V_THREADS, basis_kernel, v_kernel
from .prep.chain import make_host

_prepare = make_host(basis_kernel, v_kernel, V_THREADS, 2, k_image=(SK_OFF, SKSF_OFF, STAGE))


@cute.jit
def deco(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    rows: cute.Tensor,
    rotation: cute.Tensor,
    q4: cute.Tensor,
    q_sf: cute.Tensor,
    image: cute.Tensor,
    score: cute.Tensor,
    v_scale: cute.Tensor,
    basis: cute.Tensor,
    vmax: cute.Tensor,
    gmax: cute.Tensor,
    provisional: cute.Tensor,
    done: cute.Tensor,
    split_scratch: cute.Tensor,
    out: cute.Tensor,
    spare: Int32,
    qk_ctas: Int32,
    v_ctas: Int32,
    encode_ctas: Int32,
    full: Int32,
    split: Int32,
    middle: Int32,
    fused: Int32,
    stream: cuda.CUstream,
):
    b, s, h, _ = q.shape
    tiles = cute.ceil_div(s, 128)
    units = b * h * tiles
    pitch = h * 256
    image_addr = image.iterator.toint()
    args = (
        q.iterator.toint(),
        k.iterator.toint(),
        v.iterator.toint(),
        rows.iterator.toint(),
        rotation.iterator.toint(),
        q4.iterator.toint(),
        image_addr,
        q_sf.iterator.toint(),
        image_addr,
        score.iterator.toint(),
        image_addr,
        v_scale.iterator.toint(),
        Int64(0),
        Int64(0),
        basis.iterator.toint(),
        vmax.iterator.toint(),
        gmax.iterator.toint(),
        provisional.iterator.toint(),
        done.iterator.toint(),
        Int64(0),
        b,
        s,
        h,
        pitch,
        pitch,
        pitch,
        rows.shape[0],
        tiles,
        Int32(MIN_SCORE_LOG2),
        spare,
        2 * units,
        qk_ctas,
        units,
        v_ctas,
        encode_ctas,
        Int32(0),
        stream,
    )
    if fused != 0:
        _prepare(*args, True, False)
    else:
        _prepare(*args, False, False)

    attn_kernel(
        q4.iterator,
        q_sf.iterator,
        score.iterator,
        v_scale.iterator,
        image.iterator,
        out.iterator,
        split_scratch.iterator,
        s,
        h,
        full,
        split,
        middle,
        None,
    ).launch(grid=(full + 2 * split, 1, 1), block=(NTHREADS, 1, 1), smem=SMEM_BYTES, stream=stream)
