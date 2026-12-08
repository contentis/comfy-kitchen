import torch
from torch.nn import functional as F

from .flash_attention import _cuda_backend, _hip_backend

SLOT_MAX = 8
CTL_INTS = 2 + SLOT_MAX * 3
_device_optin = {}


def _cuda_supports(*names):
    return _cuda_backend._EXT_AVAILABLE and all(hasattr(_cuda_backend._C, name) for name in names)


def is_available(device: torch.device | None = None, key_head_dim: int = 128,
                 value_head_dim: int = 128) -> bool:
    if (device is not None and device.type != "cuda") or not torch.cuda.is_available():
        return False
    if _hip_backend is not None:
        return _hip_backend.gated_delta_decode_is_available(key_head_dim, value_head_dim)
    if (key_head_dim != 128 or value_head_dim not in range(32, 513, 32)
            or not _cuda_supports("gated_delta_decode_fused", "deltanet_conv_step")):
        return False
    if torch.cuda.get_device_capability(device) < (7, 5):
        return False
    index = device.index if device is not None and device.index is not None else torch.cuda.current_device()
    if index not in _device_optin:
        props = torch.cuda.get_device_properties(index)
        limit = getattr(props, "shared_memory_per_block_optin", None)
        _device_optin[index] = (96 * 1024 if props.major >= 8 else 0) if limit is None else limit
    warps = max(value_head_dim, 128) // 32
    scratch = 4 * (key_head_dim * (value_head_dim + 16) + 32 * warps)
    return scratch <= _device_optin[index]


def deferred_is_available(device: torch.device | int | None = None, key_head_dim: int = 128,
                          value_head_dim: int = 128) -> bool:
    if not torch.cuda.is_available() or (device is not None and torch.device(device).type != "cuda"):
        return False
    if (key_head_dim, value_head_dim) != (128, 128):
        return False
    if _hip_backend is not None:
        return _hip_backend.gated_delta_deferred_is_available(key_head_dim, value_head_dim)
    return (_cuda_supports("gated_delta_decode_deferred", "deltanet_conv_deferred")
            and torch.cuda.get_device_capability(device) >= (8, 0))


def deferred_buffers(batch: int, channels: int, heads: int, num_key_heads: int, dtype: torch.dtype,
                     device: torch.device):
    def allocate(shape, dtype):
        return torch.empty((2, batch, *shape), dtype=dtype, device=device)

    return (allocate((channels, SLOT_MAX), dtype), allocate((SLOT_MAX, channels), dtype),
            allocate((SLOT_MAX, heads, 2), torch.float32), allocate((SLOT_MAX, num_key_heads, 2), torch.float32))


def _launch(name, source, tensors, options=(), label=None):
    if _hip_backend is not None:
        accepted = getattr(_hip_backend, name)(*tensors, *options)
    else:
        packed = tuple(None if t is None else _cuda_backend._wrap_for_dlpack(t) for t in tensors)
        accepted = getattr(_cuda_backend._C, name)(
            *packed, *options, torch.cuda.current_stream(source.device).cuda_stream)
    if not accepted:
        raise RuntimeError(f"{label or name} launch rejected")


def _contiguous(tensor):
    return None if tensor is None else tensor.contiguous()


def deltanet_conv_step(proj: torch.Tensor, conv_state: torch.Tensor, conv_w: torch.Tensor,
                       conv_b: torch.Tensor | None = None,
                       snapshots: torch.Tensor | None = None) -> torch.Tensor:
    if not is_available(proj.device):
        raise RuntimeError("deltanet_conv_step requires the CUDA or HIP extension")
    batch, seq, channels = proj.shape
    out = proj.new_empty((batch, channels, seq))
    _launch("deltanet_conv_step", proj, (proj.contiguous(), conv_state,
            conv_w.reshape(channels, -1).contiguous(), _contiguous(conv_b), out, snapshots))
    return out


def _slab(buf, parity):
    return buf.index_select(0, parity.reshape(1)).squeeze(0)


def _control(ctl):
    ctl = ctl.long()
    slots, parents, program = ctl[2:CTL_INTS].split(SLOT_MAX)
    return ctl[0], ctl[1], slots, parents, program


def deltanet_conv_step_deferred(proj: torch.Tensor, conv_state: torch.Tensor, conv_w: torch.Tensor,
                                conv_b: torch.Tensor | None, proj_buf: torch.Tensor,
                                qkv_buf: torch.Tensor, ctl: torch.Tensor) -> None:
    batch, seq, channels = proj.shape
    weights = conv_w.reshape(channels, -1).contiguous()
    if deferred_is_available(proj.device):
        source = proj if _hip_backend is None else proj.contiguous()
        _launch("deltanet_conv_deferred", proj,
                (source, proj_buf, conv_state, weights, _contiguous(conv_b), qkv_buf, ctl),
                label="deltanet_conv_step_deferred")
        return

    pending, parity, slots, parent, _ = _control(ctl)
    window = conv_state.size(-1)
    previous = _slab(proj_buf, 1 - parity).index_select(1, slots).transpose(1, 2)
    history = torch.cat((conv_state, previous), dim=-1)
    commit = torch.arange(window, device=ctl.device) + pending
    conv_state.copy_(history.index_select(-1, commit))

    rows = torch.arange(seq, device=ctl.device)
    indices = [rows + window]
    back = torch.zeros_like(rows)
    for _ in range(weights.size(1) - 1):
        rows = torch.where(rows >= 0, parent[rows.clamp_min(0)], -1)
        back = back + (rows < 0)
        indices.append(torch.where(rows < 0, window - back, window + rows))
    timeline = torch.cat((conv_state, proj.transpose(1, 2)), dim=-1).float()
    samples = timeline[..., torch.stack(indices, dim=-1)]
    conv = (samples * weights.float().flip(-1)[None, :, None]).sum(-1)
    if conv_b is not None:
        conv = conv + conv_b.float()[None, :, None]
    y = conv.to(proj.dtype).float()
    y = (y / (1 + (-y).exp())).to(proj.dtype)
    slab = parity.reshape(1)
    qkv_buf.index_copy_(0, slab, F.pad(y, (0, SLOT_MAX - seq))[None])
    proj_buf.index_copy_(0, slab, F.pad(proj, (0, 0, 0, SLOT_MAX - seq))[None])


def gated_delta_decode_fused(mixed_qkv: torch.Tensor, x: torch.Tensor, w_a: torch.Tensor,
                             w_b: torch.Tensor, dt_bias: torch.Tensor, g_decay: torch.Tensor,
                             state: torch.Tensor, key_dim: int, num_key_heads: int, scale: float,
                             z: torch.Tensor, norm_weight: torch.Tensor, eps: float,
                             snapshots: torch.Tensor | None = None) -> torch.Tensor:
    batch, _, seq = mixed_qkv.shape
    heads, dk, dv = state.shape[1:]
    if not is_available(x.device, dk, dv):
        raise RuntimeError("gated_delta_decode_fused is unavailable for this device and head shape")
    result = x.new_empty((batch, seq, heads, dv))
    z = z.reshape(batch, seq, heads * dv).contiguous()
    tensors = (mixed_qkv.contiguous(), x.contiguous(), w_a.contiguous(), w_b.contiguous(),
               dt_bias, g_decay, state, result, snapshots, z, norm_weight.contiguous())
    _launch("gated_delta_decode_fused", x, tensors, (eps, key_dim, num_key_heads, scale))
    return result


def _gated_step(state, q, k, v, decay, beta):
    memory = state * decay[..., None, None]
    recalled = (k.unsqueeze(-2) @ memory).squeeze(-2)
    update = (v - recalled) * beta[..., None]
    memory = memory + k.unsqueeze(-1) * update.unsqueeze(-2)
    return memory, (q.unsqueeze(-2) @ memory).squeeze(-2)


def _unpack(data, key_dim, nk, heads, dims):
    b, _, rows = data.shape
    q, k, v = data.float().split((key_dim, key_dim, heads * dims[1]), dim=1)
    return (q.reshape(b, nk, dims[0], rows), k.reshape(b, nk, dims[0], rows),
            v.reshape(b, heads, dims[1], rows))


def _normal(q, k, ss, scale, groups):
    norm = ss.sqrt().clamp_min(1e-12).unsqueeze(2)
    return ((q / norm[..., 0] * scale).repeat_interleave(groups, dim=1),
            (k / norm[..., 1]).repeat_interleave(groups, dim=1))


def _decode_torch(x, w_a, w_b, dt_bias, g_decay, state, key_dim, nk, scale, z, norm_weight, eps,
                  qkv_buf, gates_buf, sumsq_buf, ctl):
    b, rows, _ = x.shape
    heads, dk, dv = state.shape[1:]
    pending, parity, slots, _, instructions = _control(ctl)
    factors = F.linear(x, w_a).float() + dt_bias
    decay = (g_decay * F.softplus(factors)).exp()
    beta = F.linear(x, w_b).sigmoid().float()

    q, k, v = _unpack(_slab(qkv_buf, parity)[..., :rows], key_dim, nk, heads, (dk, dv))
    ss = torch.stack((q.square().sum(2), k.square().sum(2)), dim=-1)
    for buf, data in ((gates_buf, torch.stack((decay, beta), dim=-1)),
                      (sumsq_buf, ss.transpose(1, 2))):
        buf.index_copy_(0, parity.reshape(1), F.pad(data, (0, 0, 0, 0, 0, SLOT_MAX - rows))[None])

    live = torch.arange(SLOT_MAX, device=ctl.device) < pending
    old_qkv = _slab(qkv_buf, 1 - parity).index_select(-1, slots)
    pq, pk, pv = _unpack(torch.where(live, old_qkv, 0), key_dim, nk, heads, (dk, dv))
    old_ss = _slab(sumsq_buf, 1 - parity).index_select(1, slots).transpose(1, 2)
    pq, pk = _normal(pq, pk, torch.where(live[:, None], old_ss, 1), scale, heads // nk)
    gates = _slab(gates_buf, 1 - parity).index_select(1, slots)
    prev_decay = torch.where(live[:, None], gates[..., 0], 1)
    prev_beta = torch.where(live[:, None], gates[..., 1], 0)
    memory = state
    for i in range(SLOT_MAX):
        memory, _ = _gated_step(memory, pq[..., i], pk[..., i], pv[..., i],
                                prev_decay[:, i], prev_beta[:, i])
    state.copy_(memory)

    q, k = _normal(q, k, ss, scale, heads // nk)
    output = state.new_empty((b, rows, heads, dv), dtype=torch.float32)
    # Each entry selects a row in the low four bits and advances the working state with bit 5.
    for command in instructions[:rows].unbind():
        index = (command & 15).reshape(1)
        query, key, value = (t.index_select(-1, index).squeeze(-1) for t in (q, k, v))
        d, a = (t.index_select(1, index).squeeze(1) for t in (decay, beta))
        updated, result = _gated_step(memory, query, key, value, d, a)
        memory = torch.where(command.bitwise_and(32) != 0, updated, memory)
        output.index_copy_(1, index, result.unsqueeze(1))
    output = output.to(x.dtype).float()
    normed = output * (output.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    return (normed * norm_weight.float()).to(x.dtype) * F.silu(z.view(b, rows, heads, dv))


def gated_delta_decode_deferred(x: torch.Tensor, w_a: torch.Tensor, w_b: torch.Tensor,
                                dt_bias: torch.Tensor, g_decay: torch.Tensor, state: torch.Tensor,
                                key_dim: int, num_key_heads: int, scale: float, z: torch.Tensor,
                                norm_weight: torch.Tensor, eps: float, qkv_buf: torch.Tensor,
                                gates_buf: torch.Tensor, sumsq_buf: torch.Tensor,
                                ctl: torch.Tensor) -> torch.Tensor:
    batch, seq, _ = x.shape
    heads, dk, dv = state.shape[1:]
    z = z.reshape(batch, seq, heads * dv)
    if not deferred_is_available(x.device, dk, dv):
        return _decode_torch(x, w_a, w_b, dt_bias, g_decay, state, key_dim, num_key_heads, scale, z,
                             norm_weight, eps, qkv_buf, gates_buf, sumsq_buf, ctl)
    result = x.new_empty((batch, seq, heads, dv))
    tensors = (x.contiguous(), w_a.contiguous(), w_b.contiguous(), dt_bias, g_decay, qkv_buf,
               gates_buf, sumsq_buf, ctl, state, result, z, norm_weight.contiguous())
    _launch("gated_delta_decode_deferred", x, tensors, (eps, key_dim, num_key_heads, scale))
    return result
