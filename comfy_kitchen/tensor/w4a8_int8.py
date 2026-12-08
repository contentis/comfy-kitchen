from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from .. import _dispatch
from ..registry import registry
from ._layout import register_weight_linear
from .base import BaseLayoutParams, QuantizedLayout, QuantizedTensor
from .w4a8_packed import _mma_bits, default_w4a8_codebook, unpack_w4a8_mma_weight


def quantize_w4a8_int8_weight(weight: torch.Tensor, group_size: int = 16, convrot_groupsize: int = 256,
                             symmetric: bool = True, scale_dtype: torch.dtype = torch.float8_e4m3fn,
                             codebook: bool = True, codebook_tensor: torch.Tensor | None = None,
                             stochastic_rounding: int = 0, bits: int = 4,
                             scale_search: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if scale_dtype not in (torch.float32, torch.float8_e4m3fn):
        raise ValueError(f"scale_dtype must be float32 or float8_e4m3fn, got {scale_dtype}")
    return _dispatch("quantize_w4a8_int8_weight", **locals())


def dequantize_w4a8_int8_weight(qdata: torch.Tensor, s_rel: torch.Tensor, s_channel: torch.Tensor,
                               codebook: torch.Tensor | None = None, correction: torch.Tensor | None = None,
                               group_size: int = 16, convrot_groupsize: int = 256,
                               output_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return _dispatch("dequantize_w4a8_int8_weight", **locals())


def w4a8_int8_linear(x: torch.Tensor, qdata: torch.Tensor, s_rel: torch.Tensor, s_channel: torch.Tensor,
                     codebook: torch.Tensor | None = None, correction: torch.Tensor | None = None,
                     bias: torch.Tensor | None = None, group_size: int = 16, convrot_groupsize: int = 256,
                     out_dtype: torch.dtype = torch.bfloat16, mma_packed: bool = False,
                     input_act: str | None = None, input_act_weight: torch.Tensor | None = None,
                     input_act_eps: float = 0.0, residual: torch.Tensor | None = None,
                     residual_scale: torch.Tensor | None = None) -> torch.Tensor:
    args = locals()
    args.pop("mma_packed")
    return _dispatch("w4a8_packed_linear" if mma_packed else "w4a8_int8_linear", **args)


class AsymW4A8Int8Layout(QuantizedLayout):
    QUANTIZES_INPUT = False
    MIN_SM_VERSION = (8, 0)

    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        s_channel: torch.Tensor | None = None
        correction: torch.Tensor | None = None
        codebook: torch.Tensor | None = None
        group_size: int = 16
        convrot_groupsize: int = 256
        mma_packed: bool = False
        transposed: bool = False

        def _tensor_fields(self):
            return ["scale", "s_channel", *[name for name in ("correction", "codebook")
                                             if getattr(self, name) is not None]]

        def _validate_tensor_fields(self):
            if len(self.orig_shape) != 2:
                raise ValueError(f"orig_shape must be 2D, got {self.orig_shape}")
            n, k = self.orig_shape[::-1] if self.transposed else self.orig_shape
            g, conv = self.group_size, self.convrot_groupsize
            if g < 4 or k % 16 or k % g or k % conv or (16 % g and g % 16):
                raise ValueError(f"K={k} must be divisible by 16, group_size={g}, and convrot_groupsize={conv}; "
                                 "group_size must be >=4 and divide 16 or be a multiple of 16")
            groups = k // g
            shapes = {"scale": (0,) if self.mma_packed else (n, groups), "s_channel": (n,),
                      "correction": (groups, n), "codebook": (16,)}
            for name in ("scale", "s_channel", *self._tensor_fields()[2:]):
                value = getattr(self, name)
                shape = tuple(value.shape) if value is not None else None
                if shape != shapes[name]:
                    raise ValueError(f"{name} must have shape {shapes[name]}, got {shape}")

    @classmethod
    def quantize(cls, tensor: torch.Tensor, group_size: int = 16, convrot_groupsize: int = 256,
                 symmetric: bool = True, scale_dtype: torch.dtype = torch.float8_e4m3fn,
                 codebook: bool = True, codebook_tensor: torch.Tensor | None = None,
                 stochastic_rounding: int = 0, bits: int = 4,
                 scale_search: bool = True, **kwargs) -> tuple[torch.Tensor, Params]:
        data, scale, channel, correction, book = quantize_w4a8_int8_weight(
            tensor, group_size, convrot_groupsize, symmetric, scale_dtype, codebook,
            codebook_tensor, stochastic_rounding, bits, scale_search)
        return data, cls.Params(scale, tensor.dtype, tuple(tensor.shape), channel, correction,
                                book, group_size, convrot_groupsize)

    @classmethod
    def optimize_for_gemv(cls, weight: QuantizedTensor, storage: torch.Tensor) -> QuantizedTensor:
        data, p = weight._qdata, weight.params
        if p.mma_packed or p.transposed or not data.is_cuda or torch.version.hip:
            return weight
        if not registry.is_available("cuda") or torch.cuda.get_device_capability(data.device) < (8, 0):
            return weight
        n, k = p.orig_shape
        if n % 16 or k % 256 or p.group_size != 16 or p.correction is not None or p.scale.dtype != torch.float8_e4m3fn:
            return weight
        if p.codebook is None:
            valid = data.shape[1] * 8 == k * 6
        else:
            valid = torch.equal(p.codebook.float().cpu(), default_w4a8_codebook())
        if not valid:
            return weight
        if storage.dtype != torch.uint8 or storage.ndim != 1 or not storage.is_contiguous() or storage.device != data.device:
            raise ValueError("resident storage must be a contiguous byte buffer on the weight's device")
        base = storage.data_ptr()
        start, scale_start = data.data_ptr() - base, p.scale.data_ptr() - base
        if start < 0 or scale_start < start + data.nbytes or scale_start + p.scale.nbytes > storage.nbytes:
            return weight
        from ..backends.cuda import pack_w4a8_mma_weight_
        packed = storage.narrow(0, start, data.nbytes + p.scale.nbytes).view(data.dtype)
        pack_w4a8_mma_weight_(packed, p.scale)
        return weight._copy_with(packed, replace(p, scale=p.scale.new_empty(0), mma_packed=True))

    @classmethod
    def dequantize(cls, qdata: torch.Tensor, params: Params) -> torch.Tensor:
        p = params
        scale = p.scale
        if p.mma_packed:
            shape = p.orig_shape[::-1] if p.transposed else p.orig_shape
            qdata, scale = unpack_w4a8_mma_weight(qdata, *shape)
        return dequantize_w4a8_int8_weight(qdata, scale, p.s_channel, p.codebook, p.correction,
                                          p.group_size, p.convrot_groupsize, p.orig_dtype)

    @classmethod
    def get_plain_tensors(cls, qtensor: QuantizedTensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        p = qtensor.params
        return qtensor._qdata, p.scale, p.s_channel, p.correction, p.codebook

    @classmethod
    def linear_input_act(cls, weight: QuantizedTensor, x: torch.Tensor, bias=None, input_act=None,
                         input_act_weight=None, input_act_eps=0.0, residual=None, residual_scale=None):
        if weight.params.transposed:
            return NotImplemented
        return _run(x, weight, bias, weight.dtype, input_act, input_act_weight, input_act_eps,
                    residual, residual_scale)

    @classmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params: Params) -> dict[str, torch.Tensor]:
        if params.mma_packed:
            raise ValueError("GEMV-optimized weights are resident-only; save the canonical layout")
        result = {"": qdata, "_s_rel": params.scale, "_s_channel": params.s_channel}
        for name in ("correction", "codebook"):
            value = getattr(params, name)
            if value is not None:
                result["_" + name] = value
        return result

    @classmethod
    def bits(cls, qtensor: QuantizedTensor) -> int:
        from ..backends.eager.w4a8_int8 import _w4a8_geometry
        p = qtensor.params
        if p.mma_packed:
            return _mma_bits(qtensor._qdata.numel(), *p.orig_shape)
        return _w4a8_geometry(qtensor._qdata, p.scale, p.group_size)[2]

    @classmethod
    def requantize_kwargs(cls, qtensor: QuantizedTensor) -> dict[str, object]:
        p = qtensor.params
        return dict(group_size=p.group_size, convrot_groupsize=p.convrot_groupsize,
                    symmetric=p.correction is None, codebook=p.codebook is not None,
                    codebook_tensor=p.codebook, scale_dtype=p.scale.dtype, bits=cls.bits(qtensor),
                    scale_search=False)


def _run(x, w, bias, out_dtype, *activation):
    p = w.params
    return w4a8_int8_linear(x, w._qdata, p.scale, p.s_channel, p.codebook, p.correction, bias,
                            p.group_size, p.convrot_groupsize, out_dtype, p.mma_packed, *activation)


register_weight_linear(AsymW4A8Int8Layout, lambda x, w, b, opts: _run(x, w, b, opts.get("out_dtype", w.dtype)),
                       vector_bias=True,
                       rhs_error="W4A8 GEMM expects RHS W.T. Use F.linear(x, W) or mm(x, W.t()).")
