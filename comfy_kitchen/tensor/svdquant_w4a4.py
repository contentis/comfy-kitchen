from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import torch

import comfy_kitchen as ck
from ..backends import cuda
from ..backends.eager.svdquant import _GELU_UNSIGNED_SHIFT
from ._layout import is_layout, register_weight_linear
from .base import BaseLayoutParams, QuantizedLayout, QuantizedTensor


class TensorCoreSVDQuantW4A4Layout(QuantizedLayout):
    MIN_SM_VERSION = (8, 0)
    QUANTIZES_INPUT = False

    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        proj_down: torch.Tensor
        proj_up: torch.Tensor
        smooth_factor: torch.Tensor
        act_unsigned: bool = False
        transposed: bool = False

        def _tensor_fields(self):
            return ["scale", "proj_down", "proj_up", "smooth_factor"]

    @classmethod
    def quantize(cls, tensor: torch.Tensor, **kwargs) -> tuple[torch.Tensor, Params]:
        raise NotImplementedError("SVDQuant W4A4 requires offline calibration (DeepCompressor). Load pre-quantized tensors via `from_state_dict` instead.")

    @classmethod
    def dequantize(cls, qdata: torch.Tensor, params: Params) -> torch.Tensor:
        width = params.orig_shape[1]
        identity = torch.eye(width, device=qdata.device, dtype=params.orig_dtype)
        act, ascales, low_rank = ck.quantize_svdquant_w4a4(identity, params.smooth_factor, params.proj_down)
        result = ck.scaled_mm_svdquant_w4a4(act, qdata, ascales, params.scale, low_rank, params.proj_up)
        return result[:width].T.contiguous()

    @classmethod
    def get_plain_tensors(cls, qtensor: QuantizedTensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p = qtensor.params
        return qtensor._qdata, p.scale, p.smooth_factor, p.proj_down, p.proj_up

    @classmethod
    def get_out_features_from_storage(cls, qdata: torch.Tensor) -> int:
        return int(qdata.size(0)) * (128 if qdata.ndim == 4 else 1)

    @classmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params: Params) -> dict[str, torch.Tensor]:
        return {"": qdata, **{"_" + field: getattr(params, field) for field in params._tensor_fields()}}


def _is_weight(value):
    return is_layout(value, TensorCoreSVDQuantW4A4Layout) and not value.params.transposed


def svdquant_w4a4_can_share_quant(weights: Sequence[torch.Tensor], *, validate: bool = False, trust: bool = False) -> bool:
    if not len(weights) or not all(map(_is_weight, weights)):
        return False
    first = weights[0].params
    for weight in weights[1:]:
        p = weight.params
        if bool(first.act_unsigned) != bool(p.act_unsigned):
            return False
        for a, b in ((first.smooth_factor, p.smooth_factor), (first.proj_down, p.proj_down)):
            if (a.shape, a.device, a.dtype) != (b.shape, b.device, b.dtype):
                return False
            if a.data_ptr() != b.data_ptr() and not trust and not (validate and torch.equal(a, b)):
                return False
    return True


def _check_group(weights, biases, validate, trust):
    biases = (None,) * len(weights) if biases is None else biases
    if len(biases) != len(weights):
        raise ValueError(f"got {len(weights)} weights but {len(biases)} biases")
    if not svdquant_w4a4_can_share_quant(weights, validate=validate, trust=trust):
        raise ValueError("SVDQuant weights do not share quantization parameters")
    return biases


def _prepare(x, weight):
    p = weight.params
    flat = x.reshape(-1, x.size(-1))
    shifted = flat + _GELU_UNSIGNED_SHIFT if p.act_unsigned else flat
    override = getattr(ck.registry._thread_local, "backend_override", None)
    enabled = os.getenv("COMFY_KITCHEN_SVDQUANT_DIRECT_CUDA", "1").strip().lower() not in ("0", "false", "no", "off")
    native = enabled and override in (None, "cuda") and x.is_cuda and x.device == weight.device and cuda._EXT_AVAILABLE
    backend = cuda if native else ck
    result = backend.quantize_svdquant_w4a4(shifted, p.smooth_factor, p.proj_down,
                                           act_unsigned=p.act_unsigned, lora_x=flat if p.act_unsigned else None)
    return backend, result, flat.size(0)


def _project(x, weight, bias, prepared):
    backend, (act, scales, low_rank), rows = prepared
    data, p = weight._qdata, weight.params
    out = backend.scaled_mm_svdquant_w4a4(act, data, scales, p.scale, low_rank,
                                          p.proj_up, bias, p.act_unsigned)
    features = TensorCoreSVDQuantW4A4Layout.get_out_features_from_storage(data)
    return out[:rows].reshape(*x.shape[:-1], features)


def svdquant_w4a4_grouped_linear(input_tensor: torch.Tensor, weights: Sequence[torch.Tensor],
                                biases: Sequence[torch.Tensor | None] | None = None, *,
                                validate_shared_quant: bool = False, assume_shared_quant: bool = False) -> tuple[torch.Tensor, ...]:
    if len(weights) == 0:
        return ()
    biases = _check_group(weights, biases, validate_shared_quant, assume_shared_quant)
    prepared = _prepare(input_tensor, weights[0])
    return tuple(_project(input_tensor, w, b, prepared) for w, b in zip(weights, biases))


def _cat(tensors, axis):
    rank = tensors[0].ndim
    if any(t.ndim != rank for t in tensors):
        raise ValueError("cannot fuse mixed natural/tile-packed SVDQuant tensors")
    return torch.cat(tuple(tensors), dim=0 if rank in (3, 4) else axis).contiguous()


def svdquant_w4a4_fuse_linear_weights(weights: Sequence[torch.Tensor],
                                    biases: Sequence[torch.Tensor | None] | None = None, *,
                                    validate_shared_quant: bool = False,
                                    assume_shared_quant: bool = False) -> tuple[QuantizedTensor, torch.Tensor | None, tuple[int, ...]]:
    if len(weights) == 0:
        raise ValueError("expected at least one weight")
    biases = _check_group(weights, biases, validate_shared_quant, assume_shared_quant)
    cls = TensorCoreSVDQuantW4A4Layout
    base = weights[0].params
    width = base.orig_shape[1]
    if any(w.params.orig_shape[1] != width for w in weights):
        raise ValueError("all fused SVDQuant weights must have the same input features")
    data = [w._qdata for w in weights]
    features = tuple(map(cls.get_out_features_from_storage, data))
    packed = _cat(data, 0)
    scales = _cat([w.params.scale for w in weights], 1)
    up = _cat([w.params.proj_up for w in weights], 0)
    bias = None
    if any(b is not None for b in biases):
        bias = torch.cat([up.new_zeros(n) if b is None else b for b, n in zip(biases, features)]).contiguous()
    p = cls.Params(scales, base.orig_dtype, (sum(features), width), base.proj_down, up,
                   base.smooth_factor, base.act_unsigned)
    return QuantizedTensor(packed, cls.__name__, p), bias, features


def svdquant_w4a4_fused_grouped_linear(input_tensor: torch.Tensor, fused_weight: torch.Tensor,
                                     fused_bias: torch.Tensor | None,
                                     output_features: Sequence[int]) -> tuple[torch.Tensor, ...]:
    if not _is_weight(fused_weight):
        raise TypeError("fused_weight must be a TensorCoreSVDQuantW4A4Layout QuantizedTensor")
    result = _project(input_tensor, fused_weight, fused_bias, _prepare(input_tensor, fused_weight))
    return result.split(tuple(output_features), dim=-1)


register_weight_linear(TensorCoreSVDQuantW4A4Layout, lambda x, w, b, _: _project(x, w, b, _prepare(x, w)),
                       rhs_error="SVDQuant W4A4 GEMM expects the RHS to be W.T (stored W). Use F.linear(x, W) or mm(x, W.t()).")
