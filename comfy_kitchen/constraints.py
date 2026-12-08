from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

import torch


class ShapeRule(ABC):
    @abstractmethod
    def check(self, tensor: torch.Tensor) -> bool:
        ...

    @abstractmethod
    def describe(self) -> str:
        ...


@dataclass(frozen=True)
class DivisibleBy(ShapeRule):
    dim: int
    factor: int

    def check(self, tensor: torch.Tensor) -> bool:
        return self.dim < tensor.ndim and tensor.shape[self.dim] % self.factor == 0

    def describe(self) -> str:
        return f"dim[{self.dim}] divisible by {self.factor}"


@dataclass(frozen=True)
class ExactDims(ShapeRule):
    ndim: int

    def check(self, tensor: torch.Tensor) -> bool:
        return self.ndim == tensor.ndim

    def describe(self) -> str:
        return f"exactly {self.ndim}D"


@dataclass(frozen=True)
class MinDims(ShapeRule):
    ndim: int

    def check(self, tensor: torch.Tensor) -> bool:
        return self.ndim <= tensor.ndim

    def describe(self) -> str:
        return f"at least {self.ndim}D"


@dataclass(frozen=True)
class ParamConstraint:
    dtypes: frozenset[torch.dtype] | None = None
    devices: frozenset[str] | None = None
    shape_rules: tuple[ShapeRule, ...] = ()

    def check_dtype(self, value: torch.Tensor | torch.dtype) -> bool:
        if self.dtypes is None:
            return True
        if torch.is_tensor(value):
            return value.dtype in self.dtypes
        return value in self.dtypes or type(value) in self.dtypes

    def check_device(self, tensor: torch.Tensor, default_devices: frozenset[str]) -> bool:
        devices = default_devices if self.devices is None else self.devices
        return "*" in devices or tensor.device.type in devices

    def check_shape(self, tensor: torch.Tensor) -> bool:
        return all(rule.check(tensor) for rule in self.shape_rules)


@dataclass(frozen=True)
class FunctionConstraints:
    params: dict[str, ParamConstraint] = field(default_factory=dict)
    default_devices: frozenset[str] = frozenset(("cuda", "cpu"))
    min_compute_capability: tuple[int, int] | None = None
    call_rules: tuple[Callable[[Mapping[str, object]], ValidationResult], ...] = ()

    def __hash__(self) -> int:
        return hash((tuple(sorted(self.params.items())), self.default_devices,
                     self.min_compute_capability, self.call_rules))


@dataclass
class ValidationResult:
    success: bool
    failed_param: str | None = None
    failure_reason: str | None = None

    @staticmethod
    def ok() -> ValidationResult:
        return ValidationResult(True)

    @staticmethod
    def fail(param: str, reason: str) -> ValidationResult:
        return ValidationResult(False, param, reason)


def validate_param(name: str, value: torch.Tensor | torch.dtype | None,
                   constraint: ParamConstraint, default_devices: frozenset[str]) -> ValidationResult:
    if value is not None:
        if not constraint.check_dtype(value):
            dtype = value.dtype if torch.is_tensor(value) else value
            return ValidationResult.fail(name, f"dtype {dtype} not in {set(constraint.dtypes)}")
        if torch.is_tensor(value):
            if not constraint.check_device(value, default_devices):
                devices = default_devices if constraint.devices is None else constraint.devices
                return ValidationResult.fail(name, f"device {value.device.type} not in {set(devices)}")
            for rule in constraint.shape_rules:
                if not rule.check(value):
                    return ValidationResult.fail(name, f"shape {list(value.shape)} fails: {rule.describe()}")
    return ValidationResult.ok()


def validate_function_call(constraints: FunctionConstraints,
                           kwargs: Mapping[str, torch.Tensor | torch.dtype | None],
                           compute_capability: tuple[int, int] | None = None) -> ValidationResult:
    minimum = constraints.min_compute_capability
    if minimum is not None:
        if compute_capability is None:
            return ValidationResult.fail("__hardware__", "CUDA compute capability required but not available")
        if compute_capability < minimum:
            major, minor = compute_capability
            return ValidationResult.fail("__hardware__",
                f"compute capability {major}.{minor} < required {minimum[0]}.{minimum[1]}")
    for name, spec in constraints.params.items():
        result = validate_param(name, kwargs.get(name), spec, constraints.default_devices)
        if not result.success:
            return result
    for rule in constraints.call_rules:
        result = rule(kwargs)
        if not result.success:
            return result
    return ValidationResult.ok()


def _match_qkv(kwargs):
    q = kwargs.get("q")
    if q is not None:
        for name in ("k", "v"):
            other = kwargs.get(name)
            if other is None:
                continue
            if other.shape != q.shape:
                return ValidationResult.fail(name, f"must have the same shape as q {tuple(q.shape)}, got {tuple(other.shape)}")
            if other.dtype != q.dtype:
                return ValidationResult.fail(name, f"must have the same dtype as q ({q.dtype}), got {other.dtype}")
            if other.device != q.device:
                return ValidationResult.fail(name, f"must be on the same device as q ({q.device}), got {other.device}")
    return ValidationResult.ok()


def na3d_common_call_rule(kwargs):
    result = _match_qkv(kwargs)
    if not result.success:
        return result
    for name in ("kernel_size", "is_causal"):
        values = kwargs.get(name)
        if values is not None and len(values) != 3:
            return ValidationResult.fail(name, f"must have 3 elements, got {len(values)}")
    kernel = kwargs.get("kernel_size")
    if kernel is not None and min(kernel) < 1:
        return ValidationResult.fail("kernel_size", f"entries must be positive, got {list(kernel)}")
    return result


def sol_attn_common_call_rule(kwargs):
    result = _match_qkv(kwargs)
    if not result.success:
        return result
    q = kwargs.get("q")
    if q is not None:
        if q.shape[-1] != 128:
            return ValidationResult.fail("q", "head_dim must be 128")
        for name in ("block_len", "coarse_gate"):
            tensor = kwargs.get(name)
            if tensor is None:
                continue
            count = (q.shape[1] + 63) // 64
            if name == "block_len" and (tensor.dtype != torch.int32 or tensor.shape != (count,)):
                return ValidationResult.fail(name, f"must be int32 of shape ({count},), got {tensor.dtype} {tuple(tensor.shape)}")
            if name == "coarse_gate" and tensor.shape != q.shape:
                return ValidationResult.fail(name, f"must have q's shape {tuple(q.shape)}, got {tuple(tensor.shape)}")
            if tensor.device != q.device:
                return ValidationResult.fail(name, f"must be on {q.device}, got {tensor.device}")
    for name in ("sink_blocks", "sink_q"):
        bounds = kwargs.get(name)
        if bounds is None:
            continue
        if len(bounds) != 2:
            return ValidationResult.fail(name, f"must have 2 elements [start, end), got {len(bounds)}")
        if min(bounds) < 0:
            return ValidationResult.fail(name, f"entries must be non-negative, got {list(bounds)}")
        if bounds[1] < bounds[0]:
            return ValidationResult.fail(name, f"must be [start, end) with end >= start, got {list(bounds)}")
    ratio = kwargs.get("topk_ratio")
    if ratio and not 0 < ratio < 1:
        return ValidationResult.fail("topk_ratio", f"must be 0 or in (0, 1), got {ratio}")
    budget = kwargs.get("token_aug") or 0
    if not 0 <= budget <= 256 or budget % 64:
        return ValidationResult.fail("token_aug", f"must be 0 or a multiple of 64 up to 256, got {budget}")
    return result


def with_out_param(base: FunctionConstraints) -> FunctionConstraints:
    return replace(base, params=dict(base.params, out=ParamConstraint(
        dtypes=base.params["x"].dtypes, shape_rules=(ExactDims(5),))))


def with_w4a8_packed_storage(base: FunctionConstraints) -> FunctionConstraints:
    packed = {key: replace(base.params[key], shape_rules=(ExactDims(1),))
              for key in ("qdata", "s_rel")}
    return replace(base, params=base.params | packed)
