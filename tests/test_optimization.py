from contextlib import contextmanager
from importlib import metadata
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.optimization import Region, RegionTracer, _build, try_weighted


class Block(torch.nn.Module):
    def __init__(self, value=1.0):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.tensor(value))
        self.enabled = True

    def forward(self, x):
        return torch.relu(x + self.offset)


def replace(gm):
    node = next(n for n in gm.graph.nodes if n.target == torch.relu)
    node.target = torch.neg
    return True


def prepare(monkeypatch, model, rewrite=replace, provider=None, *, signature=None, matches=None):
    trace = Mock(side_effect=lambda m, variant: RegionTracer().trace(m))
    rule = Region(
        ("default",),
        lambda m, x: "default" if m.enabled else None,
        trace,
        rewrite,
        signature or (lambda m: m.offset.shape),
        matches=matches,
    )
    entry = SimpleNamespace(load=lambda: lambda model: {k: rule for k, _ in model.named_children()})
    entries = SimpleNamespace(select=lambda **kwargs: [entry])
    monkeypatch.setattr(
        metadata, "distribution", lambda name: SimpleNamespace(entry_points=entries)
    )
    return ck.optimize_model(model, plugin="test", weight_provider=provider), trace


def test_missing_plugin():
    assert not ck.optimize_model(Block(), plugin="ck-missing-optimizer-test")


def twice(x):
    return x * 2


def negate(x):
    return -x


@pytest.mark.parametrize("matched", [False, True])
def test_plan_build_does_not_register_retrace_wrappers(monkeypatch, matched):
    from torch.fx import _symbolic_trace as fx_trace

    class WrappedBlock(torch.nn.Module):
        def forward(self, x):
            return twice(x)

    def trace(module, variant):
        return RegionTracer(autowrap_functions=(twice,)).trace(module)

    def rewrite(gm):
        (node,) = (n for n in gm.graph.nodes if n.target is twice)
        if matched:
            # A rewrite can introduce wrapped nodes before the final codegen.
            node.target = negate
            node.meta["is_wrapped"] = True
        return matched

    registry = fx_trace._wrapped_fns_to_patch.copy()
    monkeypatch.setattr(fx_trace, "_wrapped_fns_to_patch", registry)
    before = set(registry)
    module = WrappedBlock()
    rule = Region(("default",), None, trace, rewrite, None)
    for _ in range(3):
        fn = _build(module, rule, "default")
        if matched:
            assert fn(module, torch.tensor(3)) == -3
        else:
            assert fn is None
        assert module(torch.tensor(3)) == 6
    assert set(registry) == before


@torch.inference_mode()
def test_trace_once_and_use_live_parameters(monkeypatch):
    model = torch.nn.Sequential(Block(1.0), Block(2.0)).eval()
    plan, trace = prepare(monkeypatch, model)
    assert len(plan) == 2 and trace.call_count == 1
    assert "forward" not in vars(model[0])
    x = torch.zeros(4)
    with plan.activate():
        torch.testing.assert_close(model[0](x), x - 1)
        torch.testing.assert_close(model[1](x), x - 2)
        model[1].offset.fill_(4)
        torch.testing.assert_close(model[1](x[:2]), x[:2] - 4)
        model[0].enabled = False
        torch.testing.assert_close(model[0](x), x + 1)
        model[1].train()
        torch.testing.assert_close(model[1](x), x + 4)
    assert trace.call_count == 1
    assert all("forward" not in vars(m) for m in model)


def test_failed_rewrite_is_isolated(monkeypatch):
    def fail(gm):
        replace(gm)
        raise ValueError("invalid candidate")

    model = torch.nn.Sequential(Block()).eval()
    plan, _ = prepare(monkeypatch, model, fail)
    assert not plan
    assert model(torch.tensor(1.0)) == 2.0


def test_custom_forward_survives(monkeypatch):
    model = torch.nn.Sequential(Block()).eval()
    plan, _ = prepare(monkeypatch, model)

    def custom(x):
        return x + 3

    model[0].forward = custom
    with plan.activate(), torch.inference_mode():
        assert model(torch.tensor(1.0)) == 4.0
    assert model[0].forward is custom


@pytest.mark.parametrize("decline", [True, False])
def test_borrow_scope_and_failure(monkeypatch, decline):
    events = []

    @contextmanager
    def provider(layers, x):
        events.append("open")
        try:
            yield None if decline else ((layers[0].offset, None),)
        finally:
            events.append("close")

    def kernel(x, pairs):
        assert pairs[0][0] is model[0].offset
        events.append("launch")
        raise RuntimeError("launch failed")

    model = torch.nn.Sequential(Block()).eval()
    plan, _ = prepare(monkeypatch, model, provider=provider)
    x = torch.tensor(1.0)
    if decline:
        with plan.activate():
            assert try_weighted(model, x, kernel) is None
        assert events == ["open", "close"]
    else:
        with pytest.raises(RuntimeError, match="launch failed"), plan.activate():
            try_weighted(model, x, kernel)
        assert events == ["open", "launch", "close"]
    assert try_weighted(model, x, kernel) is None
    assert "forward" not in vars(model[0])


def test_cleanup_after_body_exception(monkeypatch):
    model = torch.nn.Sequential(Block()).eval()
    plan, _ = prepare(monkeypatch, model)
    with torch.inference_mode():
        with pytest.raises(ValueError), plan.activate():
            assert model(torch.tensor(1.0)) == -2
            raise ValueError("cancelled")
        assert "forward" not in vars(model[0])
        assert model(torch.tensor(1.0)) == 2
        with plan.activate():
            assert model(torch.tensor(1.0)) == -2


@torch.inference_mode()
def test_fast_guard_checks_live_structure_without_rebuilding_signature(monkeypatch):
    model = torch.nn.Sequential(Block(), Block()).eval()
    signature = Mock(side_effect=lambda m: m.offset.shape)
    matches = Mock(side_effect=lambda m, saved: m.offset.shape == saved)
    plan, trace = prepare(monkeypatch, model, signature=signature, matches=matches)
    assert trace.call_count == 1
    assert signature.call_count == 2

    with plan.activate():
        x = torch.ones(3)
        torch.testing.assert_close(model[0](x), -2 * x)
        # Replacing a parameter with the same shape keeps the live value.
        model[0].offset = torch.nn.Parameter(torch.tensor(3.0))
        torch.testing.assert_close(model[0](x[:2]), -4 * x[:2])
        model[0].offset = torch.nn.Parameter(torch.ones(3))
        torch.testing.assert_close(model[0](x), 2 * x)
        torch.testing.assert_close(model[1](x), -2 * x)
        model[1].enabled = False
        torch.testing.assert_close(model[1](x), 2 * x)
    assert matches.call_count == 4
    assert signature.call_count == 2
    assert trace.call_count == 1


def test_layer_signature_guards_nested_linears_and_keeps_weights_live():
    from comfy_kitchen.optimization import layer_signature, layers_match

    module = torch.nn.Sequential(torch.nn.Sequential(torch.nn.Linear(8, 32)))
    saved = layer_signature(module, recursive=True)
    module[0][0] = torch.nn.Linear(8, 32)
    assert layers_match(module, saved)
    module[0][0].bias = None
    assert not layers_match(module, saved)
    module[0][0] = torch.nn.Linear(16, 32)
    assert not layers_match(module, saved)


def test_replace_calls_keeps_shared_inputs_and_unrelated_mutations():
    from comfy_kitchen.optimization import replace_calls

    def forward(x, residual):
        shared = torch.abs(x)
        residual.add_(x)
        return torch.sin(shared), torch.cos(shared), shared

    def pair(x):
        return torch.sin(x), torch.cos(x)

    gm = torch.fx.symbolic_trace(forward)
    outputs = [n for n in gm.graph.nodes if n.target in (torch.sin, torch.cos)]
    replace_calls(outputs, pair, outputs[0].args, pure=(torch.abs,))
    gm.graph.lint()
    gm.recompile()
    x = torch.randn(4)
    residual = torch.zeros_like(x)
    torch.testing.assert_close(gm(x, residual), forward(x, torch.zeros_like(x)))
    torch.testing.assert_close(residual, x)


def _class_plan(monkeypatch, model, rules):
    entry = SimpleNamespace(load=lambda: lambda model: rules)
    entries = SimpleNamespace(select=lambda **kwargs: [entry])
    monkeypatch.setattr(
        metadata, "distribution", lambda name: SimpleNamespace(entry_points=entries)
    )
    return ck.optimize_model(model, plugin="test")


def swish(x):
    return x * torch.sigmoid(x)


class Swish(torch.nn.Module):
    def __init__(self, scale=1):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return swish(x) * self.scale


@torch.inference_mode()
def test_fusion_class_plan_caches_graph_and_checks_every_input(monkeypatch):
    calls = []

    @ck.fusion(swish, guard=lambda x: x.numel() <= 4)
    def fused(x):
        calls.append(x.shape)
        return torch.nn.functional.silu(x)

    class Other(Swish):
        pass

    model = torch.nn.Sequential(Swish(), Swish(), Swish(2), Other()).eval()
    trace = Mock(wraps=fused.rewrite)
    monkeypatch.setattr(fused, "rewrite", trace)
    plan = _class_plan(monkeypatch, model, {Swish: [fused]})
    assert len(plan) == 3 and trace.call_count == 2
    assert not calls
    with plan.activate():
        for size in (2, 7, 4):
            x = torch.randn(size)
            torch.testing.assert_close(model[0](x=x), swish(x))
        model[1].scale = 3
        torch.testing.assert_close(model[1](x), 3 * swish(x))
        torch.testing.assert_close(model[2](x), 2 * swish(x))
        torch.testing.assert_close(model[3](x), swish(x))
    model[0](x)
    assert calls == [(2,), (4,), (4,)]
    assert trace.call_count == 2


@torch.inference_mode()
def test_repeated_fusions_and_live_child(monkeypatch):
    class Chain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4)

        def forward(self, x):
            return torch.relu(swish(swish(self.proj(x))))

    calls = []

    @ck.fusion(swish, guard=torch.is_floating_point)
    def fused(x):
        calls.append("swish")
        return torch.nn.functional.silu(x)

    @ck.fusion(lambda x: torch.relu(x), guard=torch.is_floating_point)
    def relu(x):
        calls.append("relu")
        return x.clamp_min(0)

    model = Chain().eval()
    plan = _class_plan(monkeypatch, model, {Chain: [fused, relu]})
    assert len(plan) == 1
    model.proj = torch.nn.Linear(4, 4)
    x = torch.randn(4)
    expected = model(x)
    with plan.activate():
        torch.testing.assert_close(model(x), expected)
    assert calls == ["swish", "swish", "relu"]


def test_fusion_rejects_external_consumers_and_mutation_barriers():
    @ck.fusion(swish, guard=torch.is_floating_point)
    def fused(x):
        return torch.nn.functional.silu(x)

    def shared(x):
        y = torch.sigmoid(x)
        return x * y, y

    def mutation(x):
        y = torch.sigmoid(x)
        x.add_(1)
        return x * y

    for fn in (shared, mutation):
        assert not fused.rewrite(torch.fx.symbolic_trace(fn))


@torch.inference_mode()
def test_fusion_does_not_retry_launch_failure(monkeypatch):
    @ck.fusion(swish, guard=torch.is_floating_point)
    def broken(x):
        raise RuntimeError("launch failed")

    model = Swish().eval()
    plan = _class_plan(monkeypatch, model, {Swish: [broken]})
    with pytest.raises(RuntimeError, match="launch failed"), plan.activate():
        model(torch.ones(1))
    assert "forward" not in vars(model)


@torch.inference_mode()
def test_class_shorthand_skips_direct_weights_and_mutable_config(monkeypatch):
    @ck.fusion(swish, guard=torch.is_floating_point)
    def fused(x):
        raise AssertionError("unexpected kernel")

    model = torch.nn.Sequential(Swish(), Swish(), Swish()).eval()
    model[0].config = {}
    model[1].offset = torch.nn.Parameter(torch.ones(1))
    plan = _class_plan(monkeypatch, model, {Swish: [fused]})
    assert len(plan) == 1
    model[2].register_buffer("state", torch.ones(1))
    x = torch.randn(4)
    expected = model(x)
    with plan.activate():
        torch.testing.assert_close(model(x), expected)


def test_fusion_rejects_mutating_pattern():
    @ck.fusion(lambda x: x.relu_(), guard=torch.is_floating_point)
    def fused(x):
        return torch.relu(x)

    with pytest.raises(ValueError, match="pure expressions"):
        fused.rewrite(torch.fx.symbolic_trace(Swish()))
