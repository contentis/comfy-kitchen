import torch


def trim_rope_freqs(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    if min(x.ndim, freqs_cis.ndim) >= 3:
        length = x.size(2)
        if length != 1 and length < freqs_cis.size(2):
            return freqs_cis.narrow(2, 0, length)
    return freqs_cis


def _byte_span(tensor):
    start = end = tensor.storage_offset()
    for size, stride in zip(tensor.shape, tensor.stride()):
        delta = (size - 1) * stride
        start += min(delta, 0)
        end += max(delta, 0)
    width = tensor.element_size()
    return start * width, (end + 1) * width


def _separate_rows(x, y):
    if (x.shape, x.stride()) != (y.shape, y.stride()) or not x.ndim or x.stride(-1) != 1:
        return False
    # Packed QKV views can occupy separate columns of the same strided rows.
    width = 1
    for axis in reversed(range(x.ndim)):
        if x.stride(axis) != width:
            break
        width *= x.size(axis)
    else:
        return False
    strides = [x.stride(i) for i in range(axis + 1) if x.size(i) > 1]
    if not strides or min(strides) <= 0:
        return False
    period = min(strides)
    offset = abs(x.storage_offset() - y.storage_offset())
    return width <= offset <= period - width and all(s % period == 0 for s in strides)


def _tensors_overlap(x: torch.Tensor, y: torch.Tensor) -> bool:
    if not x.numel() or not y.numel() or x.device != y.device:
        return False
    if x.untyped_storage().data_ptr() != y.untyped_storage().data_ptr():
        return False
    a, b = _byte_span(x)
    c, d = _byte_span(y)
    return a < d and c < b and not _separate_rows(x, y)


def detect_rms_rope_bnhd(x: torch.Tensor, freqs_cis: torch.Tensor, rot_dim: int = 0) -> bool | None:
    if x.ndim != 4 or freqs_cis.ndim != 6:
        return None
    b, first, second, width = x.shape
    fb, f1, f2, *tail = freqs_cis.shape
    rot = rot_dim or width
    if not width or width % 2 or rot % 2 or rot > width or tail != [rot // 2, 2, 2] or fb not in (1, b):
        return None
    if f1 == 1 and f2 in (1, second):
        return False
    if f2 == 1 and f1 in (1, first):
        return True
    return None


def check_rope_inplace(*xs: torch.Tensor, readonly: tuple[torch.Tensor, ...] = ()) -> None:
    if any(t.requires_grad for t in (*xs, *readonly)):
        raise RuntimeError("in-place RoPE operations are inference-only and do not support autograd")
    for tensor in xs:
        span = 1
        for stride, size in sorted((abs(s), n) for s, n in zip(tensor.stride(), tensor.shape) if n > 1):
            if stride < span:
                raise ValueError("in-place RoPE requires views without internal overlap")
            span = stride * size
    if len(xs) == 2 and _tensors_overlap(*xs):
        raise ValueError("paired in-place RoPE requires non-overlapping input storage")
    if any(_tensors_overlap(t, r) for t in xs for r in readonly):
        raise ValueError("in-place RoPE inputs must not overlap frequencies or scales")
