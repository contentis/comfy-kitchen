import logging
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from functools import cached_property
from threading import Lock, local
from typing import Any

import torch

from .constraints import FunctionConstraints, ValidationResult, validate_function_call
from .exceptions import BackendNotFoundError, BackendNotImplementedError, NoCapableBackendError

logger = logging.getLogger("comfy_kitchen.dispatch")


class BackendRegistry:
    def __init__(self):
        self._priority = ["ascend", "cuda", "triton", "eager"]
        self._disabled = set()
        self._unavailable = {}
        self._backends = {}
        self._capabilities = {}
        self._constraints = {}
        self._lock = Lock()
        self._thread_local = local()

    @cached_property
    def _compute_capability(self) -> tuple[int, int] | None:
        if torch.cuda.is_available():
            try:
                props = torch.cuda.get_device_properties(torch.cuda.current_device())
                return props.major, props.minor
            except Exception:
                pass
        return None

    def register(self, name: str, module, capabilities: dict[str, FunctionConstraints]):
        with self._lock:
            self._backends[name] = module
            self._capabilities[name] = set(capabilities)
            self._constraints.update({(name, key): spec for key, spec in capabilities.items()})
            self._unavailable.pop(name, None)

    def get_constraints(self, backend_name: str, func_name: str) -> FunctionConstraints | None:
        return self._constraints.get((backend_name, func_name))

    def mark_unavailable(self, name: str, reason: str):
        with self._lock:
            self._unavailable[name] = reason

    def disable(self, backend_name: str):
        with self._lock:
            self._disabled.add(backend_name)

    def enable(self, backend_name: str):
        with self._lock:
            self._disabled.discard(backend_name)

    def set_priority(self, priority_list: list[str]):
        with self._lock:
            self._priority = list(priority_list)

    def is_available(self, backend_name: str) -> bool:
        return backend_name in self._backends and backend_name not in self._disabled

    def list_backends(self) -> dict:
        return {
            name: dict(available=name in self._backends, disabled=name in self._disabled,
                       unavailable_reason=self._unavailable.get(name),
                       capabilities=sorted(self._capabilities.get(name, ())))
            for name in set(self._priority).union(self._backends, self._unavailable)
        }

    def validate_backend_for_call(self, backend_name: str, func_name: str,
                                  kwargs: Mapping[str, Any]) -> ValidationResult:
        if not self.is_available(backend_name):
            return ValidationResult.fail("__backend__", self._unavailable.get(backend_name, "not available"))
        if func_name not in self._capabilities.get(backend_name, ()):
            return ValidationResult.fail("__function__", "not implemented")
        spec = self.get_constraints(backend_name, func_name)
        return ValidationResult.ok() if spec is None else validate_function_call(spec, kwargs, self._compute_capability)

    def get_capable_backend(self, func_name: str, kwargs: Mapping[str, Any] | None = None) -> str:
        failures = {}
        override = getattr(self._thread_local, "backend_override", None)
        candidates = [(name, False) for name in self._priority]
        if override:
            candidates.insert(0, (override, True))
        for name, forced in candidates:
            if not self.is_available(name):
                if forced:
                    failures[name] = "not available"
                continue
            if func_name not in self._capabilities.get(name, ()):
                if forced:
                    failures[name] = "not implemented"
                continue
            if kwargs:
                result = self.validate_backend_for_call(name, func_name, kwargs)
                if not result.success:
                    failures[name] = f"{result.failed_param}: {result.failure_reason}"
                    continue
            logger.debug("Backend %s selected for %s" + (" (override)" if forced else ""), name, func_name)
            return name
        raise NoCapableBackendError(func_name, failures)

    def get_implementation(self, func_name: str, backend: str | None = None,
                           kwargs: Mapping[str, Any] | None = None) -> Callable:
        if not backend:
            backend = self.get_capable_backend(func_name, kwargs)
        else:
            if backend not in self._backends:
                raise BackendNotFoundError(backend, self._unavailable.get(backend, "not registered"))
            if backend in self._disabled:
                raise BackendNotFoundError(backend, "disabled")
            if func_name not in self._capabilities[backend]:
                raise BackendNotImplementedError(backend, func_name)
            if kwargs:
                result = self.validate_backend_for_call(backend, func_name, kwargs)
                if not result.success:
                    raise NoCapableBackendError(func_name, {backend: f"{result.failed_param}: {result.failure_reason}"})
        return getattr(self._backends[backend], func_name)

    @contextmanager
    def use_backend(self, backend_name: str):
        if not self.is_available(backend_name):
            reason = "disabled" if backend_name in self._disabled else "not registered"
            raise BackendNotFoundError(backend_name, self._unavailable.get(backend_name, reason))
        state = vars(self._thread_local)
        previous = state.get("backend_override")
        state["backend_override"] = backend_name
        try:
            yield
        finally:
            if previous is None:
                state.pop("backend_override", None)
            else:
                state["backend_override"] = previous


registry = BackendRegistry()
