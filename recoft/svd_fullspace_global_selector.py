"""Global parameter-budget allocation for full-space SVD channel selection.

The per-matrix selector in :mod:`recoft.svd_fullspace_selector` answers a
different question from this module: given one matrix, which input channel
best explains its remaining SVD residual?  This module keeps that exact
conditional rule, but lets Q/K/V matrices across all transformer layers
compete for a single *parameter* budget.

There is deliberately no candidate pool and no per-matrix ``K_max``.  At any
time a matrix contributes only its current best conditional channel to a
global priority queue.  When that matrix wins, its selected covariance row is
computed, its Cholesky state is updated, and it rescans every remaining input
channel before contributing its next candidate.  Consequently, each matrix's
allocation is always a prefix of its own exact full-space forward-selection
sequence.

The module is independent of DeepSpeed.  Distributed callers can pass the
same ``reduce_sum`` and rank-zero proposal-broadcast callback used by the
fixed-K selector.  The callback is invoked for the initial proposals and for
each winner's re-proposal, which keeps ranks on an identical global heap.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import heapq
import math
import numbers
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch

from .svd_fullspace_selector import (
    CachedCovarianceRows,
    FullSpaceCalibration,
    FullSpaceForwardSelector,
    FullSpaceSelectionResult,
    LayerActivationCache,
    MatrixKey,
    ReduceSum,
    SelectionProposal,
)


ProposalSynchronizer = Callable[
    [Mapping[MatrixKey, Optional[SelectionProposal]]],
    Mapping[MatrixKey, Optional[SelectionProposal]],
]


def _matrix_key_sort_key(key: MatrixKey) -> Tuple[int, str]:
    """Canonical ordering shared by the full-space selection implementation."""
    return int(key[1]), str(key[0])


@dataclass(frozen=True)
class GlobalSelectionStep:
    """One globally allocated conditional channel.

    ``normalized_gain`` is ``delta / (0.5 * target_energy + energy_epsilon)``.
    It remains the matrix-local residual coverage increment independent of the
    loss-aware energy exponent.  ``utility`` is the beta-aware score that won
    the global heap.
    """

    selection_index: int
    matrix_key: MatrixKey
    channel_idx: int
    gain: float
    normalized_gain: float
    utility: float
    importance: float
    parameter_cost: int
    used_parameter_budget: int
    remaining_parameter_budget: int


@dataclass(frozen=True)
class FinalMarginalUtility:
    """Latest canonical next-channel marginal utility for one matrix.

    The proposal is retained when it is synchronized, before budget filtering.
    It therefore describes the next matrix-local conditional channel after the
    final allocated prefix without triggering a further covariance-row query.
    """

    matrix_key: MatrixKey
    channel_idx: Optional[int]
    gain: Optional[float]
    normalized_gain: Optional[float]
    utility: Optional[float]
    conditional_variance: Optional[float]
    residual_norm_sq: Optional[float]
    parameter_cost: int
    status: str
    eligible: bool
    fits_remaining_budget: bool
    budget_shortfall: Optional[int]


@dataclass(frozen=True)
class GlobalBudgetBoundaryDiagnostic:
    """Why the global allocator stopped at its final integer-budget frontier."""

    stop_reason: str
    remaining_parameter_budget: int
    eligible_next_count: int
    feasible_next_count: int
    budget_infeasible_next_count: int
    unavailable_next_count: int
    nonpositive_utility_next_count: int
    minimum_eligible_parameter_cost: Optional[int]
    minimum_eligible_cost_shortfall: Optional[int]
    uniform_eligible_parameter_cost: Optional[int]
    uniform_cost_remainder: Optional[int]
    best_eligible_candidate: Optional[FinalMarginalUtility]
    best_feasible_candidate: Optional[FinalMarginalUtility]
    best_budget_infeasible_candidate: Optional[FinalMarginalUtility]
    last_selected_utility: Optional[float]
    minimum_selected_utility: Optional[float]


@dataclass(frozen=True)
class MarginalUtilitySequenceDiagnostic:
    """Committed per-matrix marginal-utility trend diagnostics."""

    matrix_key: MatrixKey
    selected_count: int
    transition_count: int
    increase_count: int
    increase_rate: float
    max_increase_ratio: float
    last_selected_utility: Optional[float]
    minimum_selected_utility: Optional[float]


@dataclass(frozen=True)
class MarginalUtilitySequenceAggregateDiagnostic:
    """Aggregate committed marginal-utility trend diagnostics."""

    selected_matrix_count: int
    selected_channel_count: int
    transition_count: int
    increase_count: int
    increase_rate: float
    max_increase_ratio: float
    last_selected_utility: Optional[float]
    minimum_selected_utility: Optional[float]


@dataclass(frozen=True)
class GlobalBudgetSelectionResult:
    """Final matrix prefixes and accounting from global budget allocation."""

    matrix_results: Mapping[MatrixKey, FullSpaceSelectionResult]
    allocated_counts: Mapping[MatrixKey, int]
    parameter_costs: Mapping[MatrixKey, int]
    matrix_importance: Mapping[MatrixKey, float]
    steps: Tuple[GlobalSelectionStep, ...]
    utility_mode: str
    energy_beta: float
    final_marginal_utilities: Mapping[MatrixKey, FinalMarginalUtility]
    boundary_diagnostic: GlobalBudgetBoundaryDiagnostic
    marginal_utility_sequences: Mapping[MatrixKey, MarginalUtilitySequenceDiagnostic]
    marginal_utility_sequence_aggregate: MarginalUtilitySequenceAggregateDiagnostic
    marginal_utility_increase_tolerance: float
    total_parameter_budget: int
    used_parameter_budget: int
    remaining_parameter_budget: int
    budget_rejected_matrix_keys: Tuple[MatrixKey, ...]
    nonpositive_utility_matrix_keys: Tuple[MatrixKey, ...]
    unavailable_matrix_keys: Tuple[MatrixKey, ...]
    diagnostics: Mapping[str, Union[bool, float, int, str]]


@dataclass(frozen=True)
class _Candidate:
    """Current heap candidate for one matrix."""

    proposal: SelectionProposal
    utility: float
    normalized_gain: float
    version: int


def _validate_parameter_budget(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError("total_parameter_budget must be an integer.")
    budget = int(value)
    if budget < 0:
        raise ValueError("total_parameter_budget must be non-negative.")
    return budget


def _validate_costs(
    parameter_costs: Mapping[MatrixKey, int],
    matrix_keys: Sequence[MatrixKey],
) -> Dict[MatrixKey, int]:
    if not isinstance(parameter_costs, Mapping):
        raise TypeError("parameter_costs must be a mapping keyed by MatrixKey.")

    expected = set(matrix_keys)
    supplied = set(parameter_costs)
    missing = expected.difference(supplied)
    extras = supplied.difference(expected)
    if missing or extras:
        raise ValueError(
            "parameter_costs must cover exactly the calibrated matrices; "
            f"missing={sorted(missing, key=_matrix_key_sort_key)}, "
            f"extras={sorted(extras, key=_matrix_key_sort_key)}."
        )

    costs: Dict[MatrixKey, int] = {}
    for matrix_key in matrix_keys:
        value = parameter_costs[matrix_key]
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise TypeError(f"Parameter cost for {matrix_key} must be an integer.")
        cost = int(value)
        if cost <= 0:
            raise ValueError(f"Parameter cost for {matrix_key} must be positive.")
        costs[matrix_key] = cost
    return costs


def _validate_importance(
    matrix_importance: Optional[Mapping[MatrixKey, float]],
    matrix_keys: Sequence[MatrixKey],
    *,
    required: bool,
) -> Dict[MatrixKey, float]:
    if matrix_importance is None:
        if required:
            raise ValueError("matrix_importance is required for utility_mode='loss_aware'.")
        return {matrix_key: 1.0 for matrix_key in matrix_keys}
    if not isinstance(matrix_importance, Mapping):
        raise TypeError("matrix_importance must be a mapping keyed by MatrixKey.")

    expected = set(matrix_keys)
    supplied = set(matrix_importance)
    missing = expected.difference(supplied)
    extras = supplied.difference(expected)
    if missing or extras:
        raise ValueError(
            "matrix_importance must cover exactly the calibrated matrices; "
            f"missing={sorted(missing, key=_matrix_key_sort_key)}, "
            f"extras={sorted(extras, key=_matrix_key_sort_key)}."
        )

    importance: Dict[MatrixKey, float] = {}
    for matrix_key in matrix_keys:
        value = float(matrix_importance[matrix_key])
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(
                f"Importance for {matrix_key} must be finite and non-negative."
            )
        importance[matrix_key] = value
    return importance


def _validate_energy_beta(value: float) -> float:
    """Validate the loss-aware residual-energy normalization exponent."""
    try:
        beta = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError("energy_beta must be a real number in [0, 1].") from error
    if not math.isfinite(beta) or beta < 0.0 or beta > 1.0:
        raise ValueError("energy_beta must be finite and lie in [0, 1].")
    return beta


def _synchronize_proposals(
    local_proposals: Mapping[MatrixKey, Optional[SelectionProposal]],
    proposal_synchronizer: Optional[ProposalSynchronizer],
) -> Dict[MatrixKey, Optional[SelectionProposal]]:
    """Return deterministic/canonical proposals and validate callback output."""
    ordered = {
        matrix_key: local_proposals[matrix_key]
        for matrix_key in sorted(local_proposals, key=_matrix_key_sort_key)
    }
    if proposal_synchronizer is None:
        synchronized: Mapping[MatrixKey, Optional[SelectionProposal]] = ordered
    else:
        synchronized = proposal_synchronizer(ordered)
        if not isinstance(synchronized, Mapping):
            raise TypeError("proposal_synchronizer must return a mapping.")

    expected = set(ordered)
    supplied = set(synchronized)
    if expected != supplied:
        raise ValueError(
            "proposal_synchronizer must return exactly the input matrix keys; "
            f"expected={sorted(expected, key=_matrix_key_sort_key)}, "
            f"received={sorted(supplied, key=_matrix_key_sort_key)}."
        )

    canonical: Dict[MatrixKey, Optional[SelectionProposal]] = {}
    for matrix_key in ordered:
        proposal = synchronized[matrix_key]
        if proposal is not None and not isinstance(proposal, SelectionProposal):
            raise TypeError(
                "proposal_synchronizer must return SelectionProposal instances or None."
            )
        if proposal is not None:
            values = (
                float(proposal.gain),
                float(proposal.conditional_variance),
                float(proposal.residual_norm_sq),
            )
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Synchronized proposal for {matrix_key} is not finite.")
            if proposal.gain < 0.0:
                raise ValueError(f"Synchronized proposal for {matrix_key} has negative gain.")
        canonical[matrix_key] = proposal
    return canonical


def _proposal_scores(
    proposal: SelectionProposal,
    *,
    target_energy: float,
    importance: float,
    parameter_cost: int,
    utility_mode: str,
    energy_epsilon: float,
    energy_beta: float,
) -> Optional[Tuple[float, float]]:
    """Return ``(utility, normalized_gain)`` or None for a nonpositive score."""
    gain = float(proposal.gain)
    if not math.isfinite(gain) or gain <= 0.0:
        return None

    half_energy = 0.5 * float(target_energy)
    if not math.isfinite(half_energy) or half_energy <= 0.0:
        return None
    energy_scale = half_energy + energy_epsilon
    normalized_gain = gain / energy_scale
    if not math.isfinite(normalized_gain) or normalized_gain <= 0.0:
        return None

    if utility_mode == "raw":
        utility = gain / parameter_cost
    elif energy_beta == 1.0:
        # Keep the existing beta=1 arithmetic exactly, including its
        # multiplication order, so prior loss-aware runs remain reproducible.
        utility = (importance / parameter_cost) * normalized_gain
    else:
        energy_normalizer = math.pow(energy_scale, energy_beta)
        utility = (importance / parameter_cost) * (gain / energy_normalizer)
    if not math.isfinite(utility) or utility <= 0.0:
        return None
    return float(utility), float(normalized_gain)


def _proposal_diagnostic_scores(
    proposal: SelectionProposal,
    *,
    target_energy: float,
    importance: float,
    parameter_cost: int,
    utility_mode: str,
    energy_epsilon: float,
    energy_beta: float,
) -> Tuple[Optional[float], Optional[float]]:
    """Return reportable utility and normalized gain, including exact zeros."""
    gain = float(proposal.gain)
    if not math.isfinite(gain):
        return None, None
    half_energy = 0.5 * float(target_energy)
    if not math.isfinite(half_energy) or half_energy <= 0.0:
        return None, None
    energy_scale = half_energy + energy_epsilon
    normalized_gain = gain / energy_scale
    if not math.isfinite(normalized_gain):
        return None, None
    if utility_mode == "raw":
        utility = gain / parameter_cost
    elif energy_beta == 1.0:
        utility = (importance / parameter_cost) * normalized_gain
    else:
        energy_normalizer = math.pow(energy_scale, energy_beta)
        utility = (importance / parameter_cost) * (gain / energy_normalizer)
    if not math.isfinite(utility):
        return None, float(normalized_gain)
    return float(utility), float(normalized_gain)


def _final_marginal_utility(
    matrix_key: MatrixKey,
    proposal: Optional[SelectionProposal],
    *,
    target_energy: float,
    importance: float,
    parameter_cost: int,
    utility_mode: str,
    energy_epsilon: float,
    energy_beta: float,
    minimum_utility: float,
    remaining_parameter_budget: int,
) -> FinalMarginalUtility:
    """Classify a retained canonical proposal at the final budget boundary."""
    if proposal is None:
        return FinalMarginalUtility(
            matrix_key=matrix_key,
            channel_idx=None,
            gain=None,
            normalized_gain=None,
            utility=None,
            conditional_variance=None,
            residual_norm_sq=None,
            parameter_cost=parameter_cost,
            status="unavailable",
            eligible=False,
            fits_remaining_budget=False,
            budget_shortfall=None,
        )

    utility, normalized_gain = _proposal_diagnostic_scores(
        proposal,
        target_energy=target_energy,
        importance=importance,
        parameter_cost=parameter_cost,
        utility_mode=utility_mode,
        energy_epsilon=energy_epsilon,
        energy_beta=energy_beta,
    )
    eligible = utility is not None and utility > minimum_utility
    fits_remaining_budget = bool(eligible and parameter_cost <= remaining_parameter_budget)
    if not eligible:
        status = "nonpositive_utility"
        budget_shortfall = None
    elif fits_remaining_budget:
        status = "feasible"
        budget_shortfall = 0
    else:
        status = "budget_infeasible"
        budget_shortfall = parameter_cost - remaining_parameter_budget
    return FinalMarginalUtility(
        matrix_key=matrix_key,
        channel_idx=int(proposal.channel_idx),
        gain=float(proposal.gain),
        normalized_gain=normalized_gain,
        utility=utility,
        conditional_variance=float(proposal.conditional_variance),
        residual_norm_sq=float(proposal.residual_norm_sq),
        parameter_cost=parameter_cost,
        status=status,
        eligible=eligible,
        fits_remaining_budget=fits_remaining_budget,
        budget_shortfall=budget_shortfall,
    )


def _candidate_priority_key(candidate: FinalMarginalUtility) -> Tuple[float, int, str, int]:
    """Use the allocator tie rule when reporting a best boundary candidate."""
    if candidate.utility is None or candidate.channel_idx is None:
        raise ValueError("Only eligible candidates have a heap priority.")
    layer_index, module_name = _matrix_key_sort_key(candidate.matrix_key)
    return -candidate.utility, layer_index, module_name, candidate.channel_idx


def _build_boundary_diagnostic(
    final_marginal_utilities: Mapping[MatrixKey, FinalMarginalUtility],
    *,
    remaining_parameter_budget: int,
    last_selected_utility: Optional[float],
    minimum_selected_utility: Optional[float],
) -> GlobalBudgetBoundaryDiagnostic:
    """Describe whether the terminal frontier was utility- or budget-limited."""
    records = tuple(final_marginal_utilities.values())
    eligible = [record for record in records if record.eligible]
    feasible = [record for record in eligible if record.fits_remaining_budget]
    infeasible = [record for record in eligible if not record.fits_remaining_budget]
    eligible_costs = [record.parameter_cost for record in eligible]
    minimum_cost = min(eligible_costs) if eligible_costs else None
    minimum_shortfall = (
        max(minimum_cost - remaining_parameter_budget, 0)
        if minimum_cost is not None else None
    )
    distinct_costs = set(eligible_costs)
    uniform_cost = (
        next(iter(distinct_costs)) if len(distinct_costs) == 1 else None
    )
    uniform_remainder = (
        remaining_parameter_budget % uniform_cost
        if uniform_cost is not None else None
    )
    if feasible:
        stop_reason = "feasible_next_exists"
    elif eligible and remaining_parameter_budget == 0:
        stop_reason = "budget_exactly_exhausted"
    elif eligible:
        stop_reason = "budget_granularity_infeasible"
    else:
        stop_reason = "no_eligible_next_proposal"
    return GlobalBudgetBoundaryDiagnostic(
        stop_reason=stop_reason,
        remaining_parameter_budget=remaining_parameter_budget,
        eligible_next_count=len(eligible),
        feasible_next_count=len(feasible),
        budget_infeasible_next_count=len(infeasible),
        unavailable_next_count=sum(
            record.status == "unavailable" for record in records
        ),
        nonpositive_utility_next_count=sum(
            record.status == "nonpositive_utility" for record in records
        ),
        minimum_eligible_parameter_cost=minimum_cost,
        minimum_eligible_cost_shortfall=minimum_shortfall,
        uniform_eligible_parameter_cost=uniform_cost,
        uniform_cost_remainder=uniform_remainder,
        best_eligible_candidate=(
            min(eligible, key=_candidate_priority_key) if eligible else None
        ),
        best_feasible_candidate=(
            min(feasible, key=_candidate_priority_key) if feasible else None
        ),
        best_budget_infeasible_candidate=(
            min(infeasible, key=_candidate_priority_key) if infeasible else None
        ),
        last_selected_utility=last_selected_utility,
        minimum_selected_utility=minimum_selected_utility,
    )


def _selection_utility_scale(
    *,
    target_energy: float,
    importance: float,
    parameter_cost: int,
    utility_mode: str,
    energy_epsilon: float,
    energy_beta: float,
) -> Optional[float]:
    if utility_mode == "raw":
        return 1.0 / parameter_cost
    half_energy = 0.5 * float(target_energy)
    if not math.isfinite(half_energy) or half_energy <= 0.0:
        return None
    energy_scale = half_energy + energy_epsilon
    if energy_beta == 1.0:
        scale = importance / (parameter_cost * energy_scale)
    else:
        energy_normalizer = math.pow(energy_scale, energy_beta)
        scale = importance / (parameter_cost * energy_normalizer)
    return float(scale) if math.isfinite(scale) else None


def _build_marginal_utility_sequence_diagnostics(
    matrix_results: Mapping[MatrixKey, FullSpaceSelectionResult],
    *,
    parameter_costs: Mapping[MatrixKey, int],
    matrix_importance: Mapping[MatrixKey, float],
    utility_mode: str,
    energy_epsilon: float,
    energy_beta: float,
    increase_tolerance: float,
    steps: Sequence[GlobalSelectionStep],
) -> Tuple[
    Dict[MatrixKey, MarginalUtilitySequenceDiagnostic],
    MarginalUtilitySequenceAggregateDiagnostic,
]:
    """Summarize committed utility increases with a relative/absolute tolerance.

    A transition is an increase when ``u[t+1] > u[t] + eps *
    max(1, abs(u[t]))``.  Ratios use ``max(abs(u[t]), eps)`` as their
    denominator, so a zero predecessor remains reportable and finite.
    """
    per_matrix: Dict[MatrixKey, MarginalUtilitySequenceDiagnostic] = {}
    total_selected = 0
    total_transitions = 0
    total_increases = 0
    aggregate_max_ratio = 1.0
    for matrix_key in sorted(matrix_results, key=_matrix_key_sort_key):
        result = matrix_results[matrix_key]
        scale = _selection_utility_scale(
            target_energy=result.target_energy,
            importance=matrix_importance[matrix_key],
            parameter_cost=parameter_costs[matrix_key],
            utility_mode=utility_mode,
            energy_epsilon=energy_epsilon,
            energy_beta=energy_beta,
        )
        values = []
        if scale is not None:
            for gain in result.gains.detach().cpu().tolist():
                utility = float(gain) * scale
                if math.isfinite(utility):
                    values.append(utility)
        selected_count = len(values)
        transition_count = max(selected_count - 1, 0)
        increase_count = 0
        max_ratio = 1.0
        for previous, current in zip(values, values[1:]):
            threshold = previous + increase_tolerance * max(1.0, abs(previous))
            if current > threshold:
                increase_count += 1
                max_ratio = max(
                    max_ratio, current / max(abs(previous), increase_tolerance)
                )
        per_matrix[matrix_key] = MarginalUtilitySequenceDiagnostic(
            matrix_key=matrix_key,
            selected_count=selected_count,
            transition_count=transition_count,
            increase_count=increase_count,
            increase_rate=(
                increase_count / transition_count if transition_count else 0.0
            ),
            max_increase_ratio=max_ratio,
            last_selected_utility=values[-1] if values else None,
            minimum_selected_utility=min(values) if values else None,
        )
        total_selected += selected_count
        total_transitions += transition_count
        total_increases += increase_count
        aggregate_max_ratio = max(aggregate_max_ratio, max_ratio)

    selected_utilities = [float(step.utility) for step in steps]
    aggregate = MarginalUtilitySequenceAggregateDiagnostic(
        selected_matrix_count=sum(
            diagnostic.selected_count > 0 for diagnostic in per_matrix.values()
        ),
        selected_channel_count=total_selected,
        transition_count=total_transitions,
        increase_count=total_increases,
        increase_rate=(
            total_increases / total_transitions if total_transitions else 0.0
        ),
        max_increase_ratio=aggregate_max_ratio,
        last_selected_utility=(
            selected_utilities[-1] if selected_utilities else None
        ),
        minimum_selected_utility=(
            min(selected_utilities) if selected_utilities else None
        ),
    )
    return per_matrix, aggregate


def _make_selectors(
    calibration: FullSpaceCalibration,
    activation_cache: LayerActivationCache,
    *,
    ridge_relative: float,
    reduce_sum: Optional[ReduceSum],
    covariance_compute_dtype: torch.dtype,
    covariance_compute_device: Optional[Union[str, torch.device]],
    solve_dtype: torch.dtype,
    min_conditional_variance: float,
    min_conditional_variance_relative: float,
    min_cholesky_pivot: float,
    coverage_tolerance: float,
) -> Tuple[Dict[MatrixKey, FullSpaceForwardSelector], Dict[int, CachedCovarianceRows]]:
    """Build one shared row provider per layer and one selector per matrix."""
    keys_by_layer: Dict[int, List[MatrixKey]] = defaultdict(list)
    for matrix_key in calibration.matrices:
        keys_by_layer[int(matrix_key[1])].append(matrix_key)

    selectors: Dict[MatrixKey, FullSpaceForwardSelector] = {}
    row_providers: Dict[int, CachedCovarianceRows] = {}
    for layer_index in sorted(keys_by_layer):
        layer_statistics = calibration.layer(layer_index)
        row_provider = CachedCovarianceRows(
            activation_cache,
            layer_statistics,
            reduce_sum=reduce_sum,
            compute_dtype=covariance_compute_dtype,
            compute_device=covariance_compute_device,
        )
        row_providers[layer_index] = row_provider
        for matrix_key in sorted(keys_by_layer[layer_index], key=_matrix_key_sort_key):
            selectors[matrix_key] = FullSpaceForwardSelector(
                calibration.matrix(matrix_key),
                layer_statistics,
                row_provider.rows,
                ridge_relative=ridge_relative,
                solve_dtype=solve_dtype,
                min_conditional_variance=min_conditional_variance,
                min_conditional_variance_relative=min_conditional_variance_relative,
                min_cholesky_pivot=min_cholesky_pivot,
                coverage_tolerance=coverage_tolerance,
            )
    return selectors, row_providers


def select_fullspace_channels_global_budget(
    calibration: FullSpaceCalibration,
    activation_cache: LayerActivationCache,
    parameter_costs: Mapping[MatrixKey, int],
    total_parameter_budget: int,
    *,
    matrix_importance: Optional[Mapping[MatrixKey, float]] = None,
    utility_mode: str = "raw",
    ridge_relative: float = 1e-4,
    energy_epsilon: float = 1e-12,
    energy_beta: float = 1.0,
    minimum_utility: float = 0.0,
    reduce_sum: Optional[ReduceSum] = None,
    proposal_synchronizer: Optional[ProposalSynchronizer] = None,
    covariance_compute_dtype: torch.dtype = torch.float32,
    covariance_compute_device: Optional[Union[str, torch.device]] = None,
    solve_dtype: torch.dtype = torch.float64,
    min_conditional_variance: float = 1e-12,
    min_conditional_variance_relative: float = 0.0,
    min_cholesky_pivot: float = 1e-12,
    coverage_tolerance: float = 1e-10,
    marginal_utility_increase_tolerance: float = 1e-12,
) -> GlobalBudgetSelectionResult:
    """Allocate a shared parameter budget across exact matrix-local prefixes.

    Args:
        calibration: Global normalized activation/SVD statistics from the
            full-space calibration collector.
        activation_cache: Rank-local cache from the same calibration pass.
        parameter_costs: Cost of selecting one input channel in each matrix,
            normally that matrix's ``d_out`` because one channel is one output
            column of the delta matrix.
        total_parameter_budget: Maximum sum of selected matrix costs.
        matrix_importance: Non-negative matrix-level task importance.  It is
            mandatory for ``loss_aware`` utility and optional for ``raw``.
        utility_mode: ``'raw'`` ranks by ``delta / cost``.  ``'loss_aware'``
            ranks by ``importance * delta / (cost * (0.5 * E + eps)**beta)``.
        energy_beta: ``beta`` in the loss-aware residual-energy normalization,
            constrained to ``[0, 1]``.  ``1.0`` is the prior full relative-
            coverage behavior; ``0.5`` partially normalizes residual energy.
            It has no effect in ``raw`` mode.
        proposal_synchronizer: Optional rank-zero proposal broadcast callback.
            It has the same mapping-based contract as the fixed-K selector.

    A matrix exposes only its next conditional channel to the heap.  Selecting
    a matrix advances it by exactly one channel, obtains only that covariance
    row, and then rescans all of its remaining channels.  No fixed matrix,
    layer, or candidate-pool quota is used.

    ``minimum_utility`` defaults to zero, so zero-gain/zero-importance
    candidates do not consume parameter budget.  This intentionally prevents
    a zero-utility prefix item from being purchased only to reveal a later
    item: the allocator is a greedy predicted-gain-per-parameter method.
    """
    if not calibration.matrices:
        raise ValueError("Global selection requires at least one calibrated matrix.")
    if utility_mode not in {"raw", "loss_aware"}:
        raise ValueError("utility_mode must be either 'raw' or 'loss_aware'.")
    if ridge_relative < 0.0:
        raise ValueError("ridge_relative must be non-negative.")
    if not math.isfinite(float(energy_epsilon)) or energy_epsilon <= 0.0:
        raise ValueError("energy_epsilon must be finite and positive.")
    validated_energy_beta = _validate_energy_beta(energy_beta)
    if not math.isfinite(float(minimum_utility)) or minimum_utility < 0.0:
        raise ValueError("minimum_utility must be finite and non-negative.")
    if min_conditional_variance < 0.0 or min_conditional_variance_relative < 0.0:
        raise ValueError("Conditional-variance floors must be non-negative.")
    if min_cholesky_pivot < 0.0:
        raise ValueError("min_cholesky_pivot must be non-negative.")
    if (
        not math.isfinite(float(marginal_utility_increase_tolerance))
        or marginal_utility_increase_tolerance <= 0.0
    ):
        raise ValueError(
            "marginal_utility_increase_tolerance must be finite and positive."
        )

    budget = _validate_parameter_budget(total_parameter_budget)
    matrix_keys = tuple(sorted(calibration.matrices, key=_matrix_key_sort_key))
    costs = _validate_costs(parameter_costs, matrix_keys)
    importance = _validate_importance(
        matrix_importance,
        matrix_keys,
        required=utility_mode == "loss_aware",
    )
    selectors, row_providers = _make_selectors(
        calibration,
        activation_cache,
        ridge_relative=float(ridge_relative),
        reduce_sum=reduce_sum,
        covariance_compute_dtype=covariance_compute_dtype,
        covariance_compute_device=covariance_compute_device,
        solve_dtype=solve_dtype,
        min_conditional_variance=float(min_conditional_variance),
        min_conditional_variance_relative=float(min_conditional_variance_relative),
        min_cholesky_pivot=float(min_cholesky_pivot),
        coverage_tolerance=float(coverage_tolerance),
    )

    used_budget = 0
    steps: List[GlobalSelectionStep] = []
    budget_rejected = set()
    nonpositive_utility = set()
    unavailable = set()
    versions: Dict[MatrixKey, int] = {matrix_key: 0 for matrix_key in matrix_keys}
    live_candidates: Dict[MatrixKey, _Candidate] = {}
    latest_canonical_proposals: Dict[MatrixKey, Optional[SelectionProposal]] = {}
    # (-utility, layer, module_name, channel, version, matrix_key).  The
    # deterministic key resolves equal utility without depending on dict order.
    heap: List[Tuple[float, int, str, int, int, MatrixKey]] = []

    def enqueue(
        matrix_key: MatrixKey,
        proposal: Optional[SelectionProposal],
    ) -> None:
        """Classify one matrix's current candidate and optionally queue it."""
        latest_canonical_proposals[matrix_key] = proposal
        if proposal is None:
            unavailable.add(matrix_key)
            return
        selector = selectors[matrix_key]
        index = int(proposal.channel_idx)
        if index < 0 or index >= selector.input_dim or index in selector.selected_indices:
            raise ValueError(
                f"Synchronized proposal for {matrix_key} has invalid channel {index}."
            )

        score = _proposal_scores(
            proposal,
            target_energy=calibration.matrix(matrix_key).target_energy,
            importance=importance[matrix_key],
            parameter_cost=costs[matrix_key],
            utility_mode=utility_mode,
            energy_epsilon=float(energy_epsilon),
            energy_beta=validated_energy_beta,
        )
        if score is None or score[0] <= float(minimum_utility):
            nonpositive_utility.add(matrix_key)
            return
        if used_budget + costs[matrix_key] > budget:
            budget_rejected.add(matrix_key)
            return

        utility, normalized_gain = score
        versions[matrix_key] += 1
        candidate = _Candidate(
            proposal=proposal,
            utility=utility,
            normalized_gain=normalized_gain,
            version=versions[matrix_key],
        )
        live_candidates[matrix_key] = candidate
        layer_index, module_name = _matrix_key_sort_key(matrix_key)
        heapq.heappush(
            heap,
            (
                -utility,
                layer_index,
                module_name,
                index,
                candidate.version,
                matrix_key,
            ),
        )

    # Retain every matrix's initial canonical proposal, even when its cost
    # already exceeds B.  It is a score-only scan and enables an honest final
    # budget-frontier diagnostic without requesting any covariance rows.
    initial_local = {
        matrix_key: selectors[matrix_key].propose_next()
        for matrix_key in matrix_keys
    }
    for matrix_key, proposal in _synchronize_proposals(
        initial_local, proposal_synchronizer
    ).items():
        enqueue(matrix_key, proposal)

    while heap:
        winner_key: Optional[MatrixKey] = None
        winner: Optional[_Candidate] = None
        while heap:
            _, _, _, _, version, matrix_key = heapq.heappop(heap)
            candidate = live_candidates.get(matrix_key)
            if candidate is None or candidate.version != version:
                continue
            del live_candidates[matrix_key]
            winner_key = matrix_key
            winner = candidate
            break
        if winner_key is None or winner is None:
            break

        cost = costs[winner_key]
        if used_budget + cost > budget:
            # This should only occur if a caller mutates state behind this
            # pure API, but retaining the guard makes the budget invariant
            # explicit and protects against stale heap entries.
            budget_rejected.add(winner_key)
            continue

        proposal = winner.proposal
        selector = selectors[winner_key]
        layer_index = int(winner_key[1])
        covariance_row = row_providers[layer_index].rows([proposal.channel_idx])[0]
        selector.commit(proposal, covariance_row)
        used_budget += cost
        remaining_budget = budget - used_budget
        steps.append(
            GlobalSelectionStep(
                selection_index=len(steps),
                matrix_key=winner_key,
                channel_idx=int(proposal.channel_idx),
                gain=float(proposal.gain),
                normalized_gain=float(winner.normalized_gain),
                utility=float(winner.utility),
                importance=float(importance[winner_key]),
                parameter_cost=cost,
                used_parameter_budget=used_budget,
                remaining_parameter_budget=remaining_budget,
            )
        )

        # Re-propose only the winner.  `FullSpaceForwardSelector.propose_next`
        # scans every unselected input channel and thus preserves exact
        # full-space conditional selection without an artificial K_max.
        next_local = {winner_key: selector.propose_next()}
        next_canonical = _synchronize_proposals(next_local, proposal_synchronizer)
        enqueue(winner_key, next_canonical[winner_key])

    matrix_results = {
        matrix_key: selectors[matrix_key].result()
        for matrix_key in matrix_keys
    }
    allocated_counts = {
        matrix_key: int(matrix_results[matrix_key].indices.numel())
        for matrix_key in matrix_keys
    }
    accounted_budget = sum(allocated_counts[key] * costs[key] for key in matrix_keys)
    if accounted_budget != used_budget:
        raise RuntimeError(
            "Global allocation accounting mismatch: "
            f"steps report {used_budget}, result prefixes report {accounted_budget}."
        )
    if used_budget > budget:
        raise RuntimeError("Global allocation exceeded the requested parameter budget.")

    if set(latest_canonical_proposals) != set(matrix_keys):
        raise RuntimeError(
            "Global allocation did not retain a final canonical proposal for "
            "every calibrated matrix."
        )
    remaining_budget = budget - used_budget
    final_marginal_utilities = {
        matrix_key: _final_marginal_utility(
            matrix_key,
            latest_canonical_proposals[matrix_key],
            target_energy=calibration.matrix(matrix_key).target_energy,
            importance=importance[matrix_key],
            parameter_cost=costs[matrix_key],
            utility_mode=utility_mode,
            energy_epsilon=float(energy_epsilon),
            energy_beta=validated_energy_beta,
            minimum_utility=float(minimum_utility),
            remaining_parameter_budget=remaining_budget,
        )
        for matrix_key in matrix_keys
    }
    marginal_utility_sequences, marginal_utility_sequence_aggregate = (
        _build_marginal_utility_sequence_diagnostics(
            matrix_results,
            parameter_costs=costs,
            matrix_importance=importance,
            utility_mode=utility_mode,
            energy_epsilon=float(energy_epsilon),
            energy_beta=validated_energy_beta,
            increase_tolerance=float(marginal_utility_increase_tolerance),
            steps=steps,
        )
    )
    boundary_diagnostic = _build_boundary_diagnostic(
        final_marginal_utilities,
        remaining_parameter_budget=remaining_budget,
        last_selected_utility=(
            marginal_utility_sequence_aggregate.last_selected_utility
        ),
        minimum_selected_utility=(
            marginal_utility_sequence_aggregate.minimum_selected_utility
        ),
    )

    if boundary_diagnostic.feasible_next_count > 0:
        raise RuntimeError(
            "Global allocation terminated while an eligible next channel still "
            "fits the remaining parameter budget. This indicates an allocator "
            "heap or budget-accounting inconsistency."
        )

    diagnostics: Dict[str, Union[bool, float, int, str]] = {
        "candidate_pool_used": False,
        "matrix_count": len(matrix_keys),
        "selected_channel_count": len(steps),
        "utility_mode": utility_mode,
        "minimum_utility": float(minimum_utility),
        "energy_epsilon": float(energy_epsilon),
        "energy_beta": validated_energy_beta,
        "budget_exhausted": used_budget == budget,
        "budget_rejected_matrix_count": len(budget_rejected),
        "nonpositive_utility_matrix_count": len(nonpositive_utility),
        "unavailable_matrix_count": len(unavailable),
        "final_boundary_stop_reason": boundary_diagnostic.stop_reason,
        "final_eligible_next_count": boundary_diagnostic.eligible_next_count,
        "final_feasible_next_count": boundary_diagnostic.feasible_next_count,
        "final_budget_infeasible_next_count": (
            boundary_diagnostic.budget_infeasible_next_count
        ),
        "marginal_utility_transition_count": (
            marginal_utility_sequence_aggregate.transition_count
        ),
        "marginal_utility_increase_count": (
            marginal_utility_sequence_aggregate.increase_count
        ),
        "marginal_utility_increase_rate": (
            marginal_utility_sequence_aggregate.increase_rate
        ),
    }
    return GlobalBudgetSelectionResult(
        matrix_results=matrix_results,
        allocated_counts=allocated_counts,
        parameter_costs=dict(costs),
        matrix_importance=dict(importance),
        steps=tuple(steps),
        final_marginal_utilities=dict(final_marginal_utilities),
        boundary_diagnostic=boundary_diagnostic,
        marginal_utility_sequences=dict(marginal_utility_sequences),
        marginal_utility_sequence_aggregate=(
            marginal_utility_sequence_aggregate
        ),
        marginal_utility_increase_tolerance=float(
            marginal_utility_increase_tolerance
        ),
        utility_mode=utility_mode,
        energy_beta=validated_energy_beta,
        total_parameter_budget=budget,
        used_parameter_budget=used_budget,
        remaining_parameter_budget=remaining_budget,
        budget_rejected_matrix_keys=tuple(sorted(budget_rejected, key=_matrix_key_sort_key)),
        nonpositive_utility_matrix_keys=tuple(
            sorted(nonpositive_utility, key=_matrix_key_sort_key)
        ),
        unavailable_matrix_keys=tuple(sorted(unavailable, key=_matrix_key_sort_key)),
        diagnostics=diagnostics,
    )


__all__ = [
    "FinalMarginalUtility",
    "GlobalBudgetBoundaryDiagnostic",
    "GlobalBudgetSelectionResult",
    "GlobalSelectionStep",
    "MarginalUtilitySequenceAggregateDiagnostic",
    "MarginalUtilitySequenceDiagnostic",
    "ProposalSynchronizer",
    "select_fullspace_channels_global_budget",
]
