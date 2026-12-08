import torch

if torch.version.hip:
    from .backends import hip as backend
    from .backends.hip import _dl as wrap_for_dlpack
else:
    from .backends import cuda as backend
    from .backends.cuda import _wrap_for_dlpack as wrap_for_dlpack


def is_available(device: torch.device | None = None) -> bool:
    if (device is not None and device.type != "cuda") or not torch.cuda.is_available():
        return False
    if not backend._EXT_AVAILABLE or not all(hasattr(backend._C, name) for name in ("_int8_decode", "_int8_decode_update")):
        return False
    return backend.has_wmma() if torch.version.hip else torch.cuda.get_device_capability(device) >= (8, 0)


def _call(name, tensors, option, device):
    args = [wrap_for_dlpack(tensor) for tensor in tensors]
    getattr(backend._C, name)(*args, option, torch.cuda.current_stream(device).cuda_stream)


class Int8DecodeCache:
    def __init__(self, batch, heads, capacity, device):
        shape = (batch, (capacity + 511) // 512, heads)
        self.key = torch.zeros((*shape, 512, 256), device=device, dtype=torch.int8)
        self.value = self.key.new_empty((*shape, 256, 512))
        self.key_scale = self.key.new_empty((*shape, 32), dtype=torch.float32)
        self.value_scale = self.key_scale.new_empty((*shape, 256))

    def update(self, key, value, length, initialize=False):
        _call("_int8_decode_update",
              (key, value, self.key, self.value, self.key_scale, self.value_scale, length),
              initialize, key.device)

    def attend(self, query, length):
        batch, heads, seq, dim = query.shape
        _, pages, kv_heads = self.key.shape[:3]
        q = query.reshape(batch, kv_heads, -1, dim).contiguous()
        qi = torch.empty_like(q, dtype=torch.int8)
        qs = q.new_empty((batch, kv_heads, 64), dtype=torch.float32)
        split_shape = (batch, pages * (8 if torch.version.hip else 1), kv_heads, q.size(2))
        partial = q.new_empty((*split_shape, dim))
        partial_lse = qs.new_empty(split_shape)
        result = q.new_empty((batch, seq, heads * dim))
        lse = qs.new_empty((batch, heads, seq))
        _call("_int8_decode", (q, qi, qs, self.key, self.value, self.key_scale, self.value_scale,
                               length, partial, partial_lse, result, lse), seq, q.device)
        return result, lse
