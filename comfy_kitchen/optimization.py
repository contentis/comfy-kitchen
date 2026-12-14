"""Model-local FX plans for explicitly selected, trusted optimizer distributions."""

import logging
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from importlib import metadata
from threading import Lock
from collections.abc import Callable

import torch
from torch import fx, nn

logger = logging.getLogger(__name__)
_active = ContextVar("kitchen_plan", default=None)
_trace_lock = Lock()


class RegionTracer(fx.Tracer):
    """Keep host-managed layers opaque while exposing their data dependencies."""

    def __init__(self, *, leaves=(), **kwargs):
        super().__init__(**kwargs)
        self.leaves = leaves

    def is_leaf_module(self, module, name):
        return isinstance(module, self.leaves) or super().is_leaf_module(module, name)


@dataclass(frozen=True)
class Region:
    """One trace per variant and structure. None from select means native execution.

    Include all non-module constants that affect the trace in signature.
    Optional matches(module, saved_signature) can check those same assumptions
    directly, without allocating a new signature on every invocation.
    The tracer must preserve the original call signature for every variant.
    """

    variants: tuple
    select: Callable
    trace: Callable
    rewrite: Callable
    signature: Callable
    matches: Callable | None = None


def try_weighted(layers, x, kernel):
    """Run on borrowed tensors only. None means decline before launching."""
    plan = _active.get()
    if plan is None or plan.weight_provider is None:
        return None
    with plan.weight_provider(layers, x) as pairs:
        return None if pairs is None else kernel(x, pairs)


def _build(module, rule, variant):
    graph = rule.trace(module, variant)
    # GraphModule generates code immediately. These plans are never re-traced,
    # so don't emit fx.wrap registrations for each generated Python namespace.
    for node in graph.nodes:
        node.meta.pop("is_wrapped", None)
    candidate = fx.GraphModule(module, graph)
    if not rule.rewrite(candidate):
        return None
    graph.lint()
    # The generated function runs on the live block. Never capture tensor
    # constants added by FX or plugin-specific attributes on the temporary GM.
    for node in graph.nodes:
        # The rewrite may have added wrapped calls before recompile().
        node.meta.pop("is_wrapped", None)
        if node.op == "call_module":
            module.get_submodule(node.target)
        elif node.op == "get_attr":
            parent, _, name = node.target.rpartition(".")
            owner = module.get_submodule(parent)
            if (
                name not in owner._modules
                and name not in owner._parameters
                and name not in owner._buffers
            ):
                raise ValueError(f"Unbound FX attribute {node.target}")
    candidate.recompile()
    return candidate.forward.__func__


def _dispatch(plan, module, rule, signature, variants):
    original = module.forward
    owner = weakref.ref(plan)
    select = rule.select
    matches = rule.matches

    def forward(*args, **kwargs):
        active = _active.get()
        if (
            active is not None
            and active is owner()
            and not module.training
            and not torch.is_grad_enabled()
        ):
            fn = variants.get(select(module, *args, **kwargs))
            if fn is not None:
                valid = (
                    matches(module, signature)
                    if matches is not None
                    else rule.signature(module) == signature
                )
                if valid:
                    return fn(module, *args, **kwargs)
        return original(*args, **kwargs)

    return forward


class OptimizationPlan:
    def __init__(self, weight_provider):
        self.weight_provider = weight_provider
        self._bindings = []
        self._activation_lock = Lock()

    def __len__(self):
        return len(self._bindings)

    @contextmanager
    def activate(self):
        """Route calls during one inference. Keep modules, hooks and parameter paths intact."""
        if _active.get() is not None:
            raise RuntimeError("Nested Kitchen plans are not supported")
        if not self._activation_lock.acquire(blocking=False):
            # Another context owns the temporary bindings. Its dispatchers
            # route this call to native execution via the context variable.
            yield
            return
        token = _active.set(self)
        installed = []
        try:
            for module, forward in self._bindings:
                # A concurrent caller or a custom forward always takes precedence.
                if vars(module).setdefault("forward", forward) is forward:
                    installed.append((module, forward))
            yield
        finally:
            for module, forward in installed:
                if vars(module).get("forward") is forward:
                    del vars(module)["forward"]
            _active.reset(token)
            self._activation_lock.release()


def optimize_model(model: nn.Module, *, plugin: str, weight_provider=None) -> OptimizationPlan:
    """Prepare a plan from one named local distribution, without running model inputs."""
    plan = OptimizationPlan(weight_provider)
    try:
        dist = metadata.distribution(plugin)
        (entry,) = dist.entry_points.select(group="comfy_kitchen.optimizers.v1", name="optimize")
        targets = entry.load()(model)
        cache = {}
        # FX temporarily wraps Python functions during tracing.
        with _trace_lock:
            for path, rule in targets.items():
                module = model.get_submodule(path)
                if not path or not isinstance(rule, Region) or "forward" in vars(module):
                    continue
                signature = rule.signature(module)
                key = (id(rule), type(module), signature)
                if key not in cache:
                    variants = {}
                    for variant in rule.variants:
                        try:
                            fn = _build(module, rule, variant)
                            if fn is not None:
                                variants[variant] = fn
                        except Exception:
                            logger.warning(
                                "Skipping FX variant %r at %s", variant, path, exc_info=True
                            )
                    cache[key] = variants
                if cache[key]:
                    forward = _dispatch(plan, module, rule, signature, cache[key])
                    plan._bindings.append((module, forward))
    except Exception as error:
        logger.warning("Skipping Kitchen optimizer %r: %s", plugin, error)
        return OptimizationPlan(weight_provider)
    return plan
