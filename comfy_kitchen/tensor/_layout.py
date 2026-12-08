from dataclasses import replace

import torch

from .base import QuantizedLayout, QuantizedTensor, aten, dequantize_args, register_layout_op


class ScaledLayout(QuantizedLayout):
    @classmethod
    def get_plain_tensors(cls, qtensor: QuantizedTensor) -> tuple[torch.Tensor, torch.Tensor]:
        return qtensor._qdata, qtensor.params.scale

    @classmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params) -> dict[str, torch.Tensor]:
        return {"": qdata, "_scale": params.scale}


def logical_transpose(t, args, kwargs):
    params = t.params
    return t._copy_with(params=replace(params, orig_shape=params.orig_shape[::-1],
                                       transposed=not params.transposed))


def scale_for(tensor, scale, maximum):
    if scale is None or scale == "recalculate":
        scale = tensor.abs().amax() / maximum
    return torch.as_tensor(scale, dtype=torch.float32, device=tensor.device)


def register_matmul(layout, project, ops=("linear", "mm", "addmm"), transpose=logical_transpose):
    if transpose is not None:
        register_layout_op(aten.t.default, layout)(transpose)

    def bind(kind):
        op = getattr(aten, kind).default

        @register_layout_op(op, layout)
        def run(first, args, kwargs):
            x, weight = args[1:3] if kind == "addmm" else args[:2]
            bias = args[0] if kind == "addmm" else (args[2] if kind == "linear" and len(args) > 2 else None)
            result = project(kind, x, weight, bias, kwargs)
            if result is NotImplemented:
                return op(*dequantize_args(args), **dequantize_args(kwargs))
            return result
    for kind in ops:
        bind(kind)


def is_layout(value, cls):
    return isinstance(value, QuantizedTensor) and value.layout_cls is cls


def register_weight_linear(layout, fn, *, rhs_error, vector_bias=False):
    def project(kind, x, w, bias, options):
        if not is_layout(w, layout) or (kind == "linear" and w.params.transposed):
            return NotImplemented
        if vector_bias and kind == "addmm":
            if bias.ndim != 1 or any(options.get(k, 1) != 1 for k in ("alpha", "beta")):
                return NotImplemented
        if kind != "linear" and not w.params.transposed:
            raise RuntimeError(rhs_error)
        return fn(dequantize_args(x), w, bias, options)
    register_matmul(layout, project)
