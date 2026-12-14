from importlib import metadata
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import comfy_kitchen as ck


def install(monkeypatch, select):
    entry = SimpleNamespace(load=lambda: select)
    entries = SimpleNamespace(select=lambda **kwargs: [entry])
    monkeypatch.setattr(metadata, "distribution", lambda name: SimpleNamespace(entry_points=entries))


def test_missing_plugin():
    assert ck.optimize_model(torch.nn.Identity(), plugin="ck-missing-optimizer-test") == {}


def test_no_matching_module(monkeypatch):
    install(monkeypatch, lambda model: {})
    assert ck.optimize_model(torch.nn.Identity(), plugin="test") == {}


@pytest.mark.parametrize("fail", [False, True])
def test_rewrite_isolation(monkeypatch, fail):
    def rewrite(gm):
        node = next(n for n in gm.graph.nodes if n.op == "call_function")
        node.target = torch.neg
        node.kwargs = {}
        if fail:
            raise ValueError("invalid candidate")
        return True

    callback = Mock(side_effect=rewrite)
    install(monkeypatch, lambda model: {"0": callback})
    model = torch.nn.Sequential(torch.nn.ReLU())
    replacement = ck.optimize_model(model, plugin="test")["0"]
    x = torch.tensor([-1.0, 2.0])
    torch.testing.assert_close(replacement(x), x.relu() if fail else -x)
    torch.testing.assert_close(model(x), x.relu())
    assert callback.called


def test_repeated_blocks_share_backend(monkeypatch):
    def rewrite(gm):
        return False

    install(monkeypatch, lambda model: {str(i): rewrite for i in range(len(model))})
    compile_mock = Mock()
    monkeypatch.setattr(torch, "compile", compile_mock)
    model = torch.nn.Sequential(*(torch.nn.ReLU() for _ in range(48)))
    assert len(ck.optimize_model(model, plugin="test")) == 48
    assert len({call.kwargs["backend"] for call in compile_mock.call_args_list}) == 1
