from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from typing import Any

import torch

logger = logging.getLogger(__name__)
LAYOUTS = {}
_layout_ops = {}
aten = torch.ops.aten


def register_layout_class(name: str, cls):
    LAYOUTS[name] = cls


def get_layout_class(name: str):
    return LAYOUTS[name]


@lru_cache(maxsize=1)
def get_cuda_capability() -> tuple[int, int] | None:
    return torch.cuda.get_device_capability() if torch.cuda.is_available() else None


@dataclass(frozen=True)
class BaseLayoutParams:
    scale: torch.Tensor
    orig_dtype: torch.dtype
    orig_shape: tuple[int, ...]

    def __post_init__(self):
        self._validate_tensor_fields()

    def _validate_tensor_fields(self):
        pass

    def _tensor_fields(self):
        return ["scale"]

    def _map_tensors(self, fn):
        return replace(self, **{name: fn(getattr(self, name)) for name in self._tensor_fields()})

    def to_device(self, device: torch.device) -> BaseLayoutParams:
        return self._map_tensors(lambda t: t.to(device=device))

    def clone(self) -> BaseLayoutParams:
        return self._map_tensors(torch.clone)

    def copy_from(self, src: BaseLayoutParams, non_blocking: bool = False) -> None:
        tensors = self._tensor_fields()
        for field in fields(self):
            name = field.name
            value = getattr(src, name)
            if name in tensors:
                getattr(self, name).copy_(value, non_blocking=non_blocking)
            else:
                object.__setattr__(self, name, value)


class QuantizedLayout(ABC):
    MIN_SM_VERSION = None

    @classmethod
    @abstractmethod
    def quantize(cls, tensor: torch.Tensor, **kwargs) -> tuple[torch.Tensor, Any]:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def dequantize(cls, qdata: torch.Tensor, params: Any) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def get_plain_tensors(cls, qtensor: QuantizedTensor) -> tuple[torch.Tensor, ...]:
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params: Any) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    @classmethod
    def requantize_kwargs(cls, qtensor: QuantizedTensor) -> dict[str, Any]:
        return {}

    @classmethod
    def linear_input_act(cls, weight: QuantizedTensor, x: torch.Tensor, bias=None,
                         input_act=None, input_act_weight=None, input_act_eps=0.0,
                         residual=None, residual_scale=None):
        return NotImplemented

    @classmethod
    def optimize_for_gemv(cls, weight: QuantizedTensor, storage: torch.Tensor) -> QuantizedTensor:
        return weight

    @classmethod
    def supports_fast_matmul(cls) -> bool:
        minimum = cls.MIN_SM_VERSION
        if minimum is None:
            return True
        capability = get_cuda_capability()
        return capability is not None and capability >= minimum

    @classmethod
    def get_requirements(cls) -> dict[str, Any]:
        return dict(layout=cls.__name__, min_sm_version=cls.MIN_SM_VERSION,
                    current_sm_version=get_cuda_capability(), fast_matmul_supported=cls.supports_fast_matmul())


class QuantizedTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, qdata: torch.Tensor, layout_cls: str, params: Any):
        return torch.Tensor._make_wrapper_subclass(cls, params.orig_shape, dtype=params.orig_dtype,
                                                   device=qdata.device, requires_grad=False)

    def __init__(self, qdata: torch.Tensor, layout_cls: str, params: Any):
        assert isinstance(layout_cls, str)
        self._qdata, self._layout_cls, self._params = qdata, layout_cls, params

    def __repr__(self) -> str:
        return (f"QuantizedTensor(shape={tuple(self.shape)}, storage_shape={self.storage_shape}, "
                f"layout={self._layout_cls}, dtype={self.dtype})")

    @property
    def storage_shape(self):
        return tuple(self._qdata.shape)

    @property
    def storage_dtype(self):
        return self._qdata.dtype

    @property
    def nbytes(self):
        return self._qdata.nbytes

    @property
    def padded_shape(self):
        logical_shape = getattr(self.layout_cls, "get_logical_shape_from_storage", tuple)
        return logical_shape(self.storage_shape)

    @property
    def is_padded(self):
        return self.padded_shape != self.params.orig_shape

    @property
    def layout_cls(self):
        return get_layout_class(self._layout_cls)

    @property
    def params(self):
        return self._params

    @classmethod
    def from_float(cls, tensor: torch.Tensor, layout_cls: str, **kwargs) -> QuantizedTensor:
        data, config = get_layout_class(layout_cls).quantize(tensor, **kwargs)
        return cls(data, layout_cls, config)

    def _copy_with(self, qdata=None, params=None, clone_params=True):
        data = self._qdata if qdata is None else qdata
        if params is None:
            params = self.params.clone() if clone_params else self.params
        return QuantizedTensor(data, self._layout_cls, params)

    def data_ptr(self):
        return self._qdata.data_ptr()

    def is_pinned(self):
        return self._qdata.is_pinned()

    def storage(self):
        return self._qdata.storage()

    def optimize_for_gemv(self, storage: torch.Tensor) -> QuantizedTensor:
        return self.layout_cls.optimize_for_gemv(self, storage)

    def linear_input_act(self, x: torch.Tensor, bias=None, input_act=None,
                         input_act_weight=None, input_act_eps=0.0,
                         residual=None, residual_scale=None):
        return self.layout_cls.linear_input_act(self, x, bias, input_act, input_act_weight,
                                                input_act_eps, residual, residual_scale)

    def dequantize(self) -> torch.Tensor:
        result = self.layout_cls.dequantize(self._qdata.contiguous(), self.params)
        transposed = getattr(self.params, "transposed", False)
        shape = self.params.orig_shape
        physical = shape[::-1] if transposed else shape
        if result.shape != physical:
            result = result[tuple(slice(n) for n in physical)]
        return result.t() if transposed else result

    def state_dict(self, prefix: str = "") -> dict[str, torch.Tensor]:
        return {prefix + k: v for k, v in self.layout_cls.state_dict_tensors(self._qdata, self.params).items()}

    def requantize_from_float(self, tensor: torch.Tensor, **kwargs) -> QuantizedTensor:
        options = self.layout_cls.requantize_kwargs(self) | kwargs
        return type(self).from_float(tensor, self._layout_cls, **options)

    def __tensor_flatten__(self):
        context = dict(layout_cls=self._layout_cls, params_class=type(self.params),
                       tensor_fields={}, non_tensor_fields={})
        for field in fields(self.params):
            name = field.name
            value = getattr(self.params, name)
            if isinstance(value, torch.Tensor):
                attr = "_param_" + name
                setattr(self, attr, value)
                context["tensor_fields"][name] = attr
            else:
                context["non_tensor_fields"][name] = value
        return ["_qdata", *context["tensor_fields"].values()], context

    @staticmethod
    def __tensor_unflatten__(inner_tensors, ctx, outer_size, outer_stride):
        attrs = {key: inner_tensors[attr] for key, attr in ctx["tensor_fields"].items()}
        config = ctx["params_class"](**(ctx["non_tensor_fields"] | attrs))
        return QuantizedTensor(inner_tensors["_qdata"], ctx["layout_cls"], config)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        options = {} if kwargs is None else kwargs
        if func in _tensor_ops:
            return _tensor_ops[func](args[0], args, options)
        layout = _operand_layout(args)
        if layout is not None:
            for parent in layout.__mro__:
                handler = _layout_ops.get((func, parent))
                if handler is not None:
                    return handler(args[0], args, options)
        logger.debug("Unhandled op %s for %s, dequantizing", func, layout.__name__ if layout else "unknown")
        return cls._dequant_and_fallback(func, args, options)

    @classmethod
    def _dequant_and_fallback(cls, func, args, kwargs):
        return func(*dequantize_args(args), **dequantize_args(kwargs))


def dequantize_args(args):
    match args:
        case QuantizedTensor():
            return args.dequantize()
        case dict():
            return {key: dequantize_args(value) for key, value in args.items()}
        case tuple() | list():
            return type(args)(map(dequantize_args, args))
    return args


def _operand_layout(args):
    for arg in args:
        if isinstance(arg, QuantizedTensor):
            return arg.layout_cls
        if isinstance(arg, (tuple, list)):
            for item in arg:
                if isinstance(item, QuantizedTensor):
                    return item.layout_cls
    return None


def register_layout_op(torch_op: Any, layout_cls: type[QuantizedLayout]):
    def register(handler):
        _layout_ops[torch_op, layout_cls] = handler
        return handler
    return register


def _to(qt, args, kwargs, copy=False):
    dtype, device = kwargs.get("dtype"), kwargs.get("device")
    for value in args[1:]:
        if isinstance(value, torch.dtype):
            dtype = value
        elif isinstance(value, torch.device):
            device = value
        elif isinstance(value, str):
            try:
                device = torch.device(value)
            except RuntimeError:
                pass
    device = qt.device if device is None else torch.device(device)
    dtype = qt.dtype if dtype is None else dtype
    if not copy and device == qt.device and dtype == qt.dtype:
        return qt
    if device != qt.device:
        data = qt._qdata.to(device)
        params = qt.params.to_device(device)
    else:
        data = qt._qdata.clone() if copy else qt._qdata
        params = qt.params.clone()
    return qt._copy_with(data, replace(params, orig_dtype=dtype))


def _copy(qt, args, kwargs):
    src = args[1]
    if not isinstance(src, QuantizedTensor):
        raise TypeError(f"Cannot copy {type(src).__name__} to QuantizedTensor")
    if qt._layout_cls != src._layout_cls:
        raise TypeError(f"Layout mismatch: {qt._layout_cls} vs {src._layout_cls}")
    non_blocking = kwargs.get("non_blocking", len(args) >= 3)
    qt._qdata.copy_(src._qdata, non_blocking=non_blocking)
    qt.params.copy_from(src.params, non_blocking=non_blocking)
    qt._params = replace(qt.params, orig_dtype=qt.dtype)
    return qt


def _empty(qt, args, kwargs):
    device = kwargs.get("device")
    data = torch.empty_like(qt._qdata, device=device)
    params = qt.params.clone()
    if device is not None:
        params = params.to_device(device)
    return qt._copy_with(data, replace(params, orig_dtype=kwargs.get("dtype", qt.dtype)))


_tensor_ops = {
    aten.detach.default: lambda t, a, k: t._copy_with(t._qdata.detach()),
    aten.clone.default: lambda t, a, k: t._copy_with(t._qdata.clone()),
    aten._to_copy.default: lambda t, a, k: _to(t, a, k, copy=True),
    aten.to.dtype_layout: _to,
    aten.to.dtype: _to,
    aten.contiguous.default: lambda t, a, k: t if t._qdata.is_contiguous() else t._copy_with(t._qdata.contiguous()),
    aten.is_contiguous.default: lambda t, a, k: t._qdata.is_contiguous(),
    aten.copy_.default: _copy,
    aten.empty_like.default: _empty,
    aten._has_compatible_shallow_copy_type.default: lambda t, a, k: True,
}
