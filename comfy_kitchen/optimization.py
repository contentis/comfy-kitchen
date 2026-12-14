"""Opt-in model rewrites from explicitly selected, installed distributions."""
import copy
import logging
from importlib import metadata

import torch

logger = logging.getLogger(__name__)


def _backend(rewrite):
    def compile_graph(gm, example_inputs):
        # Keep the original graph intact even if a pass fails midway.
        try:
            candidate = torch.fx.GraphModule(gm, copy.deepcopy(gm.graph))
            if rewrite(candidate):
                candidate.graph.lint()
                candidate.recompile()
                return candidate.forward
        except Exception:
            logger.warning("Kitchen rewrite failed, using original graph", exc_info=True)
        return gm.forward

    return compile_graph


def optimize_model(model: torch.nn.Module, *, plugin: str) -> dict[str, torch.nn.Module]:
    """Return optional replacements by relative module path, without changing model.

    The caller controls activation. Only pass trusted distribution names from
    local configuration. A v1 entry point returns {module_path: FX rewrite}.
    """
    try:
        dist = metadata.distribution(plugin)
        (entry,) = dist.entry_points.select(group="comfy_kitchen.optimizers.v1", name="optimize")
        passes = entry.load()(model)
        replacements = {}
        backends = {}
        for path, rewrite in passes.items():
            if not path or not callable(rewrite):
                raise ValueError(f"Invalid optimization target {path!r}")
            if any(path.startswith(other + ".") or other.startswith(path + ".") for other in replacements):
                raise ValueError(f"Overlapping optimization target {path!r}")
            module = model.get_submodule(path)
            # Dynamo guards on backend identity. Reuse it across repeated blocks.
            key = id(rewrite)
            if key not in backends:
                backends[key] = _backend(rewrite)
            replacements[path] = torch.compile(module, backend=backends[key])
        return replacements
    except Exception as error:
        logger.warning("Skipping Kitchen optimizer %r: %s", plugin, error)
        return {}
