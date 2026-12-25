"""Shared bookkeeping for dense-warm-up retention ablations.

The selector needs the dense warm-up trajectory, but an experiment may choose
to discard that trajectory before sparse training begins.  These helpers keep
the experiment's mode validation and diagnostics identical across the static
and dynamic full-space entry points.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

import torch


MatrixKey = Tuple[str, int]
WARMUP_WEIGHT_MODES = frozenset(("retain_warmup", "reset_qkv"))


@dataclass(frozen=True)
class WarmupEnergySummary:
    """Dense warm-up energy split by the selected input-channel columns."""

    total_energy: float
    selected_energy: float
    unselected_energy: float
    matrix_count: int
    selected_channel_count: int

    @property
    def unselected_fraction(self) -> float:
        if self.total_energy <= 0.0:
            return 0.0
        return self.unselected_energy / self.total_energy


def validate_warmup_weight_mode(mode: str, *, channel_sparsity: bool,
                                ft_target_scope: str) -> str:
    """Validate the experiment mode and return its canonical representation."""
    canonical_mode = str(mode).strip().lower()
    if canonical_mode not in WARMUP_WEIGHT_MODES:
        raise ValueError(
            "Unsupported --svd_warmup_weight_mode "
            f"{mode!r}; choose from {sorted(WARMUP_WEIGHT_MODES)}."
        )
    if canonical_mode == "reset_qkv":
        if not channel_sparsity:
            raise ValueError(
                "--svd_warmup_weight_mode reset_qkv requires "
                "--channel_sparsity."
            )
        if str(ft_target_scope).lower() != "qkv":
            raise ValueError(
                "reset_qkv is a controlled Q/K/V-only ablation and requires "
                "--ft_target_scope qkv. A full-scope reset must also restore "
                "every non-Q/K/V warm-up parameter."
            )
    return canonical_mode


def filter_snapshots_to_layer_range(
    snapshots: Mapping[MatrixKey, torch.Tensor],
    target_layer_range: Optional[Tuple[int, Optional[int]]],
) -> dict[MatrixKey, torch.Tensor]:
    """Return references to snapshots in ``[start, end)`` without cloning."""
    if target_layer_range is None:
        return dict(snapshots)
    start, end = target_layer_range
    start = int(start)
    end = None if end is None else int(end)
    selected = {
        (str(name), int(layer)): value
        for (name, layer), value in snapshots.items()
        if int(layer) >= start and (end is None or int(layer) < end)
    }
    if not selected:
        raise ValueError(
            "No Q/K/V snapshots fall within "
            f"target_layer_range={target_layer_range!r}."
        )
    return selected


def summarize_warmup_energy(
    weight_deltas: Mapping[MatrixKey, torch.Tensor],
    selected_channels: Mapping[MatrixKey, Sequence[int]],
) -> WarmupEnergySummary:
    """Measure how much dense warm-up energy lies outside selected columns."""
    column_energies = {}
    for raw_key, delta in weight_deltas.items():
        matrix_key = (str(raw_key[0]), int(raw_key[1]))
        if not torch.is_tensor(delta) or delta.ndim != 2:
            raise ValueError(
                f"Warm-up delta for {matrix_key!r} must be a rank-2 tensor."
            )
        column_energies[matrix_key] = delta.float().square().sum(dim=0)

    return summarize_warmup_column_energy(column_energies, selected_channels)


def summarize_warmup_column_energy(
    column_energies: Mapping[MatrixKey, torch.Tensor],
    selected_channels: Mapping[MatrixKey, Sequence[int]],
) -> WarmupEnergySummary:
    """Summarize precomputed per-input-channel dense warm-up energy."""
    total_energy = 0.0
    selected_energy = 0.0
    selected_channel_count = 0

    for raw_key, energy in column_energies.items():
        matrix_key = (str(raw_key[0]), int(raw_key[1]))
        if not torch.is_tensor(energy) or energy.ndim != 1:
            raise ValueError(
                f"Column energy for {matrix_key!r} must be a rank-1 tensor."
            )
        total_energy += float(energy.float().sum().item())

        raw_indices = selected_channels.get(raw_key, ())
        indices = [int(index) for index in raw_indices]
        if len(indices) != len(set(indices)):
            raise ValueError(f"Selected channels contain duplicates for {matrix_key!r}.")
        if not indices:
            continue
        if min(indices) < 0 or max(indices) >= int(energy.numel()):
            raise IndexError(
                f"Selected channel for {matrix_key!r} is outside "
                f"[0, {int(energy.numel())})."
            )
        index_tensor = torch.tensor(indices, device=energy.device, dtype=torch.long)
        selected_energy += float(energy.index_select(0, index_tensor).float().sum().item())
        selected_channel_count += len(indices)

    unselected_energy = max(total_energy - selected_energy, 0.0)
    return WarmupEnergySummary(
        total_energy=total_energy,
        selected_energy=selected_energy,
        unselected_energy=unselected_energy,
        matrix_count=len(column_energies),
        selected_channel_count=selected_channel_count,
    )
