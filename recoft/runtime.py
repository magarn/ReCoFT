"""Integrate selection accelerations with the shared training entry point.

The randomized SVD changes the target approximation. Incremental conditional
updates implement the same forward-selection rule without adding a Gram or
activation cache. Both initial selection and refresh use these replacements.
"""

from __future__ import annotations

import ast
import functools
from pathlib import Path
import sys
import types


def load_training_entry(path):
    """Load definitions and return the final CLI block without executing it."""
    path = Path(path).resolve()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    expected = ast.dump(ast.parse('__name__ == "__main__"', mode="eval").body)
    guards = [node for node in tree.body if isinstance(node, ast.If)
              and ast.dump(node.test) == expected]
    if len(guards) != 1 or tree.body[-1] is not guards[0] or guards[0].orelse:
        raise ValueError("Expected one final __main__ guard without an else branch.")
    module = types.ModuleType("_recoft_training_entry")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    definitions = ast.Module(body=tree.body[:-1], type_ignores=tree.type_ignores)
    main = ast.Module(body=guards[0].body, type_ignores=[])
    exec(compile(definitions, str(path), "exec"), module.__dict__)
    return module, compile(main, str(path), "exec")


def install_selection_optimizations(module, *, svd_method="randomized",
                                    selector_impl="incremental", seed=1234,
                                    power_iterations=5, oversampling=16,
                                    covariance_device="cpu"):
    """Configure this process, leaving the shared trainer unchanged on disk."""
    from recoft.approx_svd import compute_svd_targets
    from recoft.incremental_selector import IncrementalFullSpaceForwardSelector
    from recoft import svd_fullspace_global_selector as allocator

    if svd_method not in {"exact", "randomized"}:
        raise ValueError("svd_method must be exact or randomized.")
    if selector_impl not in {"standard", "incremental"}:
        raise ValueError("selector_impl must be standard or incremental.")
    if covariance_device not in {"cpu", "cuda"}:
        raise ValueError("covariance_device must be cpu or cuda.")
    if power_iterations < 0 or oversampling < 0:
        raise ValueError("SVD iterations and oversampling must be nonnegative.")

    originals = {
        "compute_fullspace_truncated_svd": module.compute_fullspace_truncated_svd,
        "select_fullspace_channels_global_budget": module.select_fullspace_channels_global_budget,
        "selector_class": allocator.FullSpaceForwardSelector,
    }
    if svd_method == "randomized":
        def randomized_targets(weight_deltas, eta=0.90, max_rank=None):
            if max_rank is None:
                raise ValueError("Randomized SVD requires --svd_max_rank.")
            targets, _ = compute_svd_targets(
                weight_deltas, method="randomized", eta=eta, max_rank=max_rank,
                seed=seed, power_iterations=power_iterations,
                oversampling=oversampling, device="cpu",
            )
            return targets

        module.compute_fullspace_truncated_svd = randomized_targets
    if selector_impl == "incremental":
        allocator.FullSpaceForwardSelector = IncrementalFullSpaceForwardSelector

    original_allocator = module.select_fullspace_channels_global_budget

    @functools.wraps(original_allocator)
    def select_with_device(*args, **kwargs):
        kwargs["covariance_compute_device"] = covariance_device
        return original_allocator(*args, **kwargs)

    module.select_fullspace_channels_global_budget = select_with_device
    return originals
