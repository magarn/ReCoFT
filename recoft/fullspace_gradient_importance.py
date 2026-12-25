"""Warm-up gradient/update importance for full-space Q/K/V allocation.

The global full-space allocator compares matrices using the first-order
warm-up importance

    I_a = max(-<Gbar_a, Delta W_a>_F, 0),

where ``Gbar_a`` is the mean gradient over *optimizer updates*, rather than
over micro-batches.  This module owns only the small lifecycle needed to
measure that quantity.  It deliberately does not import an entry point or
DeepSpeed engine, so callers can invoke it immediately after ``backward()``
and before the warm-up optimizer ``step()``.

``safe_get_full_grad`` is used when DeepSpeed exposes it (for ZeRO), with a
plain ``param.grad`` fallback for ordinary PyTorch and tests.  Gradient sums
are held as CPU ``float32`` tensors.  The final dot product uses CPU
``float64`` so the reported importance is stable even for large projections.

For distributed runs, ``reduce_sum`` receives a CPU float64 scalar and must
return its global sum (or mutate the supplied scalar in place and return
``None``).  The helper reduces both the gradient/update inner product and the
number of captured optimizer steps.  It therefore works whether gradients
are already data-parallel averages or are rank-local values.
"""

from __future__ import annotations

from typing import Callable, Dict, Mapping, Optional, Tuple

import torch

try:
    from deepspeed.utils import safe_get_full_grad as _ds_safe_get_full_grad
except Exception:
    _ds_safe_get_full_grad = None


MatrixKey = Tuple[str, int]
GradGetter = Callable[[object], Optional[torch.Tensor]]
ReduceSum = Callable[[torch.Tensor], Optional[torch.Tensor]]

_QKV_MODULE_NAMES = frozenset(("q_proj", "k_proj", "v_proj"))


def _canonical_matrix_key(key: object) -> MatrixKey:
    """Validate and normalize the matrix-key convention used by ReCoFT."""
    if not isinstance(key, tuple) or len(key) != 2:
        raise ValueError(
            "Matrix keys must be (module_name, layer_index) tuples; "
            f"received {key!r}."
        )
    module_name, layer_index = str(key[0]), int(key[1])
    if module_name not in _QKV_MODULE_NAMES:
        raise ValueError(
            "Warm-up gradient importance only supports q_proj, k_proj, and "
            f"v_proj; received {module_name!r}."
        )
    return module_name, layer_index


def _cpu_float32_matrix(value: torch.Tensor, *, name: str,
                        matrix_key: MatrixKey) -> torch.Tensor:
    """Return a checked detached CPU fp32 matrix without aliasing caller data."""
    if not isinstance(value, torch.Tensor):
        raise TypeError(
            f"{name} for {matrix_key} must be a torch.Tensor, got "
            f"{type(value).__name__}."
        )
    if value.ndim != 2:
        raise ValueError(
            f"{name} for {matrix_key} must be rank-2, got shape "
            f"{tuple(value.shape)}."
        )
    detached = value.detach().to(device="cpu", dtype=torch.float32)
    if not bool(torch.isfinite(detached).all().item()):
        raise ValueError(f"{name} for {matrix_key} contains non-finite values.")
    return detached.contiguous().clone()


def _default_grad_getter(param: object) -> Optional[torch.Tensor]:
    """Read a full DeepSpeed gradient when available, then fall back to grad."""
    grad = None
    if _ds_safe_get_full_grad is not None:
        try:
            grad = _ds_safe_get_full_grad(param)
        except Exception:
            grad = None
    if grad is None:
        grad = getattr(param, "grad", None)
    return grad


def _reduce_scalar_sum(value: torch.Tensor,
                       reduce_sum: Optional[ReduceSum]) -> torch.Tensor:
    """Apply an optional scalar all-reduce while preserving input ownership."""
    if value.ndim != 0:
        raise ValueError(f"Expected a scalar statistic, got shape {tuple(value.shape)}.")
    local = value.detach().to(device="cpu", dtype=torch.float64).clone()
    if reduce_sum is None:
        return local

    reduced = reduce_sum(local)
    if reduced is None:
        reduced = local
    if not isinstance(reduced, torch.Tensor):
        raise TypeError("reduce_sum must return a tensor or mutate its tensor in place.")
    if reduced.numel() != 1:
        raise ValueError(
            "reduce_sum must preserve scalar shape; got "
            f"shape {tuple(reduced.shape)}."
        )
    reduced = reduced.detach().to(device="cpu", dtype=torch.float64).reshape(())
    if not bool(torch.isfinite(reduced).item()):
        raise ValueError("reduce_sum returned a non-finite scalar.")
    return reduced


class WarmupQKVGradientCollector:
    """Accumulate full Q/K/V gradients once per warm-up optimizer update.

    Args:
        parameters_by_key: Q/K/V weight parameters keyed by
            ``(module_name, layer_index)``.  Under ZeRO the object can be a
            partitioned parameter because the default getter uses
            ``safe_get_full_grad`` when available.
        grad_getter: Optional test/integration hook.  It receives a parameter
            object and returns its full gradient, or ``None``.  When omitted,
            the collector uses DeepSpeed's ``safe_get_full_grad`` followed by
            ``param.grad``.

    ``accumulate_optimizer_step`` is intentionally strict: all tracked
    gradients must be present, finite, rank-2, and have stable shapes.  The
    method first validates every gradient, then mutates the sums, so a failed
    capture never creates a partially recorded optimizer step.
    """

    def __init__(
        self,
        parameters_by_key: Mapping[MatrixKey, object],
        *,
        grad_getter: Optional[GradGetter] = None,
    ) -> None:
        if not parameters_by_key:
            raise ValueError("parameters_by_key must contain at least one Q/K/V matrix.")

        canonical_parameters: Dict[MatrixKey, object] = {}
        for raw_key, parameter in parameters_by_key.items():
            key = _canonical_matrix_key(raw_key)
            if key in canonical_parameters:
                raise ValueError(f"Duplicate matrix key after normalization: {key}.")
            canonical_parameters[key] = parameter

        self._parameters = dict(sorted(
            canonical_parameters.items(), key=lambda item: (item[0][1], item[0][0])
        ))
        self._grad_getter = grad_getter or _default_grad_getter
        self._gradient_sums: Dict[MatrixKey, torch.Tensor] = {}
        self._optimizer_step_count = 0

    @property
    def matrix_keys(self) -> Tuple[MatrixKey, ...]:
        """Tracked matrix keys in deterministic layer/module order."""
        return tuple(self._parameters)

    @property
    def optimizer_step_count(self) -> int:
        """Number of successfully captured optimizer-update gradients."""
        return self._optimizer_step_count

    @property
    def gradient_sums(self) -> Dict[MatrixKey, torch.Tensor]:
        """Defensive CPU fp32 copies of the accumulated gradient sums."""
        return {key: value.clone() for key, value in self._gradient_sums.items()}

    def accumulate_optimizer_step(self) -> None:
        """Capture and sum all tracked gradients for one optimizer update.

        Call this after ``backward()`` and only at a gradient-accumulation
        boundary, before the optimizer clears or overwrites gradients.
        """
        captured: Dict[MatrixKey, torch.Tensor] = {}
        for key, parameter in self._parameters.items():
            grad = self._grad_getter(parameter)
            if grad is None:
                raise RuntimeError(
                    f"Missing full warm-up gradient for {key}; collect after "
                    "backward() and before optimizer.step()."
                )
            captured[key] = _cpu_float32_matrix(
                grad, name="Warm-up gradient", matrix_key=key
            )

        # Validate all existing sum shapes before mutating any collector state.
        for key, gradient in captured.items():
            previous_sum = self._gradient_sums.get(key)
            if previous_sum is not None and tuple(previous_sum.shape) != tuple(gradient.shape):
                raise ValueError(
                    f"Warm-up gradient shape changed for {key}: expected "
                    f"{tuple(previous_sum.shape)}, got {tuple(gradient.shape)}."
                )

        # Shape checks above complete before additions, preserving atomicity.
        for key, gradient in captured.items():
            previous_sum = self._gradient_sums.get(key)
            if previous_sum is None:
                self._gradient_sums[key] = gradient
            else:
                previous_sum.add_(gradient)

        self._optimizer_step_count += 1

    def compute_importances(
        self,
        weight_deltas: Mapping[MatrixKey, torch.Tensor],
        *,
        reduce_sum: Optional[ReduceSum] = None,
    ) -> Dict[MatrixKey, float]:
        """Return ``max(-<Gsum / T, Delta W>, 0)`` for every tracked matrix.

        Args:
            weight_deltas: CPU or device-resident warm-up deltas keyed exactly
                like ``parameters_by_key``.
            reduce_sum: Optional distributed scalar-sum callback.  It is called
                on every rank for each matrix inner product and once for the
                optimizer-step count.  It may return the reduced scalar or
                mutate its scalar input in place and return ``None``.

        Returns:
            A deterministic mapping from matrix key to non-negative Python
            float importance.
        """
        if self._optimizer_step_count <= 0:
            raise RuntimeError(
                "No optimizer-step gradients were captured; cannot compute "
                "warm-up gradient importance."
            )

        canonical_deltas: Dict[MatrixKey, torch.Tensor] = {}
        for raw_key, delta in weight_deltas.items():
            key = _canonical_matrix_key(raw_key)
            if key in canonical_deltas:
                raise ValueError(f"Duplicate weight-delta key after normalization: {key}.")
            canonical_deltas[key] = delta

        expected_keys = set(self._parameters)
        delta_keys = set(canonical_deltas)
        missing = sorted(expected_keys.difference(delta_keys), key=lambda key: (key[1], key[0]))
        unexpected = sorted(delta_keys.difference(expected_keys), key=lambda key: (key[1], key[0]))
        if missing or unexpected:
            raise ValueError(
                "weight_deltas must have exactly the collector's matrix keys; "
                f"missing={missing}, unexpected={unexpected}."
            )

        global_step_count = _reduce_scalar_sum(
            torch.tensor(float(self._optimizer_step_count), dtype=torch.float64),
            reduce_sum,
        )
        if float(global_step_count.item()) <= 0.0:
            raise ValueError("Reduced optimizer-step count must be positive.")

        importances: Dict[MatrixKey, float] = {}
        for key in self.matrix_keys:
            gradient_sum = self._gradient_sums.get(key)
            if gradient_sum is None:
                raise RuntimeError(f"No accumulated gradient sum exists for {key}.")
            delta = _cpu_float32_matrix(
                canonical_deltas[key], name="Warm-up weight delta", matrix_key=key
            )
            if tuple(delta.shape) != tuple(gradient_sum.shape):
                raise ValueError(
                    f"Warm-up delta shape mismatch for {key}: gradient sum has "
                    f"{tuple(gradient_sum.shape)}, delta has {tuple(delta.shape)}."
                )

            # Use fp64 only for the reduction scalar; stored sums stay CPU fp32.
            local_inner_product = torch.sum(
                gradient_sum.to(torch.float64) * delta.to(torch.float64)
            )
            global_inner_product = _reduce_scalar_sum(
                local_inner_product, reduce_sum
            )
            mean_alignment = global_inner_product / global_step_count
            if not bool(torch.isfinite(mean_alignment).item()):
                raise ValueError(f"Non-finite mean gradient/update alignment for {key}.")
            importances[key] = max(-float(mean_alignment.item()), 0.0)

        return importances


__all__ = [
    "GradGetter",
    "MatrixKey",
    "ReduceSum",
    "WarmupQKVGradientCollector",
]
