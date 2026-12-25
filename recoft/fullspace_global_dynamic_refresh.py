"""Utilities for non-destructive dense-probe dynamic channel refreshes.

The dynamic training entry point has two kinds of selection events:

* an initial selection after dense warm-up; and
* a fixed number of refreshes during sparse training.

At a refresh boundary, active ``LinearLayerChannelDelta`` modules must first
be materialized into their base Q/K/V weights.  A temporary dense probe may
then measure ``W_probe - W_t`` before its Q/K/V weights and RNG state are
restored.  This module keeps the non-DeepSpeed state transitions small,
explicit, and independently testable.

The restart scheduler uses the original sparse schedule at its absolute
position.  If a refresh happens after ``r`` sparse optimizer updates and the
new phase has local update ``q``, it applies

``base_lr * q / warmup_steps * m(r + warmup_steps)`` for ``q <= warmup_steps``
and ``base_lr * m(r + q)`` afterwards, where ``m`` is the no-refresh schedule
multiplier.  Hence the rebuilt optimizer starts at zero, reaches exactly the
original planned learning rate at local update 50, and subsequently follows
the original absolute schedule.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
import random
import re
from typing import (
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)

import torch
from torch import nn

try:
    import numpy as _numpy
except ImportError:  # NumPy is optional for the core pure helper module.
    _numpy = None


MatrixKey = Tuple[str, int]
LrMultiplier = Union[float, Sequence[float]]
AbsoluteLrMultiplier = Callable[[int], LrMultiplier]

_QKV_NAMES = frozenset(("q_proj", "k_proj", "v_proj"))
_QKV_MODULE_PATTERN = re.compile(
    r"(?:^|\.)layers\.(?P<layer>\d+)\.(?:self_attn\.)?"
    r"(?P<projection>q_proj|k_proj|v_proj)$"
)


@dataclass(frozen=True)
class RefreshSchedule:
    """A six-selection-event plan expressed in sparse optimizer updates.

    ``refresh_steps`` contains only the *five dynamic refreshes*.  The initial
    SVD selection is implicit at sparse update zero, so a default schedule has
    six selection events total and six non-empty sparse phases.
    """

    total_sparse_steps: int
    num_refreshes: int
    refresh_steps: Tuple[int, ...]
    phase_start_steps: Tuple[int, ...]
    phase_end_steps: Tuple[int, ...]

    @property
    def total_selection_events(self) -> int:
        """Initial selection plus all dynamic refreshes."""
        return self.num_refreshes + 1

    @property
    def initial_selection_step(self) -> int:
        """The initial dense-warm-up selection always precedes sparse step 0."""
        return 0

    @property
    def boundaries(self) -> Tuple[int, ...]:
        """Compatibility alias for the dynamic refresh update boundaries."""
        return self.refresh_steps

    def should_refresh_after(self, completed_sparse_steps: int) -> bool:
        """Return whether a refresh is due after this completed update count."""
        return int(completed_sparse_steps) in self.refresh_steps

    def refresh_number_at(self, completed_sparse_steps: int) -> Optional[int]:
        """Return the one-based refresh number due at ``completed_sparse_steps``."""
        completed = int(completed_sparse_steps)
        try:
            return self.refresh_steps.index(completed) + 1
        except ValueError:
            return None


@dataclass(frozen=True)
class MaterializedChannelDeltaModule:
    """One wrapper replaced by an ordinary ``nn.Linear`` module."""

    module_name: str
    selected_channel_indices: Tuple[int, ...]
    selected_parameter_count: int


@dataclass(frozen=True)
class MaterializeAndUnwrapResult:
    """Accounting returned after permanently materializing sparse Q/K/V deltas."""

    modules: Tuple[MaterializedChannelDeltaModule, ...]

    @property
    def module_names(self) -> Tuple[str, ...]:
        return tuple(module.module_name for module in self.modules)

    @property
    def materialized_parameter_count(self) -> int:
        return sum(module.selected_parameter_count for module in self.modules)

    @property
    def selected_channels_by_module(self) -> Mapping[str, Tuple[int, ...]]:
        return {
            module.module_name: module.selected_channel_indices
            for module in self.modules
        }


@dataclass(frozen=True)
class ProbeRngState:
    """Process-local RNG state saved around a non-destructive dense probe.

    A dense probe must not perturb the main sparse-training random stream.
    The state intentionally covers Python's :mod:`random`, NumPy when
    installed, PyTorch CPU, and every visible CUDA device when CUDA is
    available.  Dataset/sampler state remains the caller's responsibility
    because it is owned by the training loop rather than these process-global
    RNG generators.
    """

    python_state: object
    numpy_state: Optional[object]
    torch_cpu_state: torch.Tensor
    torch_cuda_states: Optional[Tuple[torch.Tensor, ...]]


@dataclass(frozen=True)
class DenseProbeSamplePlan:
    """A deterministic, rank-balanced finite sample stream for one probe.

    ``global_indices`` is interleaved by rank.  Rank ``r`` consumes
    ``global_indices[r::world_size]``, so every rank executes exactly the same
    number of local microbatches and optimizer updates.  The plan does not
    depend on a ``DistributedSampler`` epoch and can therefore be recreated
    identically when a probe needs to be retried.
    """

    dataset_size: int
    probe_steps: int
    gradient_accumulation_steps: int
    per_device_batch_size: int
    world_size: int
    seed: int
    global_indices: torch.Tensor

    @property
    def local_sample_count(self) -> int:
        """Samples consumed by one rank across the complete dense probe."""
        return (
            self.probe_steps
            * self.gradient_accumulation_steps
            * self.per_device_batch_size
        )

    @property
    def total_sample_count(self) -> int:
        """Samples consumed across all ranks, including replacement draws."""
        return self.local_sample_count * self.world_size

    @property
    def microbatches_per_rank(self) -> int:
        """Finite dataloader batches needed for the requested probe updates."""
        return self.probe_steps * self.gradient_accumulation_steps

    def indices_for_rank(self, rank: int) -> torch.Tensor:
        """Return this rank's deterministic local stream in dataloader order."""
        resolved_rank = _require_nonnegative_integral(rank, "rank")
        if resolved_rank >= self.world_size:
            raise ValueError(
                f"rank must lie in [0, {self.world_size}), received {resolved_rank}."
            )
        local = self.global_indices[resolved_rank::self.world_size]
        if int(local.numel()) != self.local_sample_count:
            raise RuntimeError(
                "Dense probe sample plan is not rank balanced: expected "
                f"{self.local_sample_count} samples for rank {resolved_rank}, "
                f"received {int(local.numel())}."
            )
        return local.detach().cpu().clone()


def _require_nonnegative_integral(value: object, argument_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{argument_name} must be an integer.")
    result = int(value)
    if result < 0:
        raise ValueError(f"{argument_name} must be non-negative.")
    return result


def _require_positive_integral(value: object, argument_name: str) -> int:
    result = _require_nonnegative_integral(value, argument_name)
    if result == 0:
        raise ValueError(f"{argument_name} must be positive.")
    return result


def build_dense_probe_sample_plan(
    dataset_size: int,
    *,
    probe_steps: int = 50,
    gradient_accumulation_steps: int = 1,
    per_device_batch_size: int,
    world_size: int = 1,
    seed: int = 0,
) -> DenseProbeSamplePlan:
    """Create a deterministic sample stream with exact dense-probe length.

    A dense probe must execute exactly ``probe_steps`` optimizer updates on
    every rank.  This requires exactly

    ``probe_steps * gradient_accumulation_steps * per_device_batch_size * world_size``

    global examples.  When the dataset is smaller than that number, sampling
    is with replacement; otherwise the plan is a deterministic subset without
    replacement.  Interleaving the global stream by rank makes each local
    stream exactly the same length without sampler padding or dropped data.
    """
    resolved_dataset_size = _require_positive_integral(dataset_size, "dataset_size")
    resolved_probe_steps = _require_positive_integral(probe_steps, "probe_steps")
    resolved_accumulation = _require_positive_integral(
        gradient_accumulation_steps,
        "gradient_accumulation_steps",
    )
    resolved_batch_size = _require_positive_integral(
        per_device_batch_size,
        "per_device_batch_size",
    )
    resolved_world_size = _require_positive_integral(world_size, "world_size")
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        raise TypeError("seed must be an integer.")
    resolved_seed = int(seed)

    total_sample_count = (
        resolved_probe_steps
        * resolved_accumulation
        * resolved_batch_size
        * resolved_world_size
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(resolved_seed)
    if total_sample_count <= resolved_dataset_size:
        sampled = torch.randperm(
            resolved_dataset_size,
            generator=generator,
            device="cpu",
        )[:total_sample_count]
    else:
        sampled = torch.randint(
            low=0,
            high=resolved_dataset_size,
            size=(total_sample_count,),
            generator=generator,
            device="cpu",
        )

    return DenseProbeSamplePlan(
        dataset_size=resolved_dataset_size,
        probe_steps=resolved_probe_steps,
        gradient_accumulation_steps=resolved_accumulation,
        per_device_batch_size=resolved_batch_size,
        world_size=resolved_world_size,
        seed=resolved_seed,
        global_indices=sampled.detach().cpu().to(dtype=torch.long).clone(),
    )


def build_refresh_boundaries(
    total_sparse_steps: int,
    *,
    num_refreshes: int = 5,
) -> RefreshSchedule:
    """Build equally spaced dynamic-refresh boundaries.

    Args:
        total_sparse_steps: Number of optimizer updates after the initial
            dense warm-up and initial channel selection.  Micro-batches do not
            count here.
        num_refreshes: Number of *dynamic* refreshes.  The default of five,
            together with the initial selection, gives six total selection
            events as requested.

    The boundaries are ``floor(i * total / (num_refreshes + 1))`` for
    ``i = 1, ..., num_refreshes``.  Every sparse phase is required to contain
    at least one optimizer update; a shorter run would create duplicate or
    zero-length refresh phases and is rejected rather than silently changing
    the requested semantics.
    """
    total = _require_nonnegative_integral(total_sparse_steps, "total_sparse_steps")
    refresh_count = _require_nonnegative_integral(num_refreshes, "num_refreshes")

    selection_events = refresh_count + 1
    if refresh_count > 0 and total < selection_events:
        raise ValueError(
            "total_sparse_steps must be at least num_refreshes + 1 so every "
            "sparse phase has at least one optimizer update; received "
            f"total_sparse_steps={total}, num_refreshes={refresh_count}."
        )

    refresh_steps = tuple(
        (total * refresh_index) // selection_events
        for refresh_index in range(1, selection_events)
    )
    phase_starts = (0,) + refresh_steps
    phase_ends = refresh_steps + (total,)
    return RefreshSchedule(
        total_sparse_steps=total,
        num_refreshes=refresh_count,
        refresh_steps=refresh_steps,
        phase_start_steps=phase_starts,
        phase_end_steps=phase_ends,
    )


def matrix_key_from_qkv_module_name(module_name: str) -> Optional[MatrixKey]:
    """Parse a standard LLaMA Q/K/V module path into ``(projection, layer)``.

    The normal Hugging Face path is
    ``model.layers.<layer>.self_attn.<q|k|v>_proj``.  The optional leading
    prefix makes the helper work both on a bare model and below a wrapper.
    Non-Q/K/V paths return ``None`` instead of raising.
    """
    match = _QKV_MODULE_PATTERN.search(str(module_name))
    if match is None:
        return None
    return match.group("projection"), int(match.group("layer"))


def _model_root(model: nn.Module) -> nn.Module:
    """Return a DeepSpeed/DataParallel inner module when one is present."""
    nested = getattr(model, "module", None)
    if isinstance(nested, nn.Module):
        return nested
    if isinstance(model, nn.Module):
        return model
    raise TypeError("model must be an nn.Module or expose an nn.Module `.module`.")


def _default_channel_delta_type() -> Type[nn.Module]:
    """Import the project wrapper lazily to keep pure helpers dependency-free."""
    from .layers import LinearLayerChannelDelta

    return LinearLayerChannelDelta


def _resolve_wrapper_type(
    wrapper_type: Optional[Type[nn.Module]],
) -> Type[nn.Module]:
    if wrapper_type is None:
        wrapper_type = _default_channel_delta_type()
    if not isinstance(wrapper_type, type) or not issubclass(wrapper_type, nn.Module):
        raise TypeError("wrapper_type must be an nn.Module subclass.")
    return wrapper_type


def _parent_and_child_name(root: nn.Module, dotted_name: str) -> Tuple[nn.Module, str]:
    """Resolve the parent of one ``named_modules`` path without DeepSpeed helpers."""
    parts = dotted_name.split(".")
    if not dotted_name or not parts[-1]:
        raise ValueError(f"Cannot replace root or empty module path: {dotted_name!r}.")

    parent = root
    for part in parts[:-1]:
        if part in parent._modules:
            parent = parent._modules[part]
        else:
            parent = getattr(parent, part)
        if not isinstance(parent, nn.Module):
            raise TypeError(
                f"Path component {part!r} in {dotted_name!r} is not an nn.Module."
            )
    return parent, parts[-1]


def _replace_child_module(parent: nn.Module, child_name: str, replacement: nn.Module) -> None:
    """Replace one registered child, including numeric ``ModuleList`` names."""
    if child_name in parent._modules:
        parent._modules[child_name] = replacement
    else:
        setattr(parent, child_name, replacement)


def _selected_indices(module: nn.Module) -> torch.Tensor:
    """Validate and normalize the active-channel index tensor for one wrapper."""
    if not hasattr(module, "index_tensor"):
        raise AttributeError("LinearLayerChannelDelta is missing `index_tensor`.")
    index_tensor = getattr(module, "index_tensor")
    if not torch.is_tensor(index_tensor):
        raise TypeError("LinearLayerChannelDelta.index_tensor must be a tensor.")
    if index_tensor.ndim != 1:
        raise ValueError(
            "LinearLayerChannelDelta.index_tensor must be rank 1, got "
            f"shape={tuple(index_tensor.shape)}."
        )
    return index_tensor.detach().to(dtype=torch.long).contiguous()


def _materialize_selected_weight_columns(module: nn.Module) -> Tuple[int, ...]:
    """Write a wrapper's effective selected columns into its base ``weight``.

    Current project wrappers store absolute selected columns.  The fallback for
    a delta-form wrapper is included for defensive compatibility, including a
    module that is already temporarily merged for checkpoint saving.
    """
    if not hasattr(module, "weight") or not isinstance(module.weight, nn.Parameter):
        raise TypeError("LinearLayerChannelDelta must expose a weight Parameter.")
    if not hasattr(module, "selected_delta"):
        raise AttributeError("LinearLayerChannelDelta is missing `selected_delta`.")

    weight = module.weight
    selected_delta = getattr(module, "selected_delta")
    if not torch.is_tensor(selected_delta) or selected_delta.ndim != 2:
        raise ValueError(
            "LinearLayerChannelDelta.selected_delta must be a rank-2 tensor."
        )
    if weight.ndim != 2:
        raise ValueError("LinearLayerChannelDelta.weight must be rank 2.")

    indices = _selected_indices(module)
    if int(indices.numel()) != int(selected_delta.shape[1]):
        raise ValueError(
            "selected_delta column count does not match index_tensor length: "
            f"{selected_delta.shape[1]} versus {indices.numel()}."
        )
    if selected_delta.shape[0] != weight.shape[0]:
        raise ValueError(
            "selected_delta output dimension does not match weight: "
            f"{selected_delta.shape[0]} versus {weight.shape[0]}."
        )
    if indices.numel() > 0:
        if int(indices.min().item()) < 0 or int(indices.max().item()) >= weight.shape[1]:
            raise IndexError("LinearLayerChannelDelta contains an out-of-range channel index.")
        if int(torch.unique(indices).numel()) != int(indices.numel()):
            raise ValueError("LinearLayerChannelDelta.index_tensor contains duplicates.")

    index_on_weight = indices.to(device=weight.device)
    absolute_weight = bool(
        getattr(module, "selected_delta_is_absolute_weight", False)
    )
    with torch.no_grad():
        if absolute_weight:
            selected_weight = selected_delta.detach()
        elif getattr(module, "delta_merged", False):
            # A delta-form wrapper has already added itself into its base.
            selected_weight = weight.detach().index_select(1, index_on_weight)
        else:
            selected_weight = (
                weight.detach().index_select(1, index_on_weight)
                + selected_delta.detach().to(device=weight.device, dtype=weight.dtype)
            )
        if indices.numel() > 0:
            weight.index_copy_(
                dim=1,
                index=index_on_weight,
                source=selected_weight.to(device=weight.device, dtype=weight.dtype),
            )
    return tuple(int(value) for value in indices.cpu().tolist())


def _linear_using_same_parameters(module: nn.Module) -> nn.Linear:
    """Create ``nn.Linear`` that references, rather than copies, weight/bias."""
    weight = module.weight
    bias = getattr(module, "bias", None)
    if bias is not None and not isinstance(bias, nn.Parameter):
        raise TypeError("LinearLayerChannelDelta.bias must be a Parameter or None.")

    # ``nn.Linear(...)`` would initialize throwaway random Parameters before
    # replacing them below, advancing the global RNG once per refresh.  Build
    # the standard module shell directly instead: nn.Linear.forward only
    # requires these registered parameters and feature attributes.
    linear = nn.Linear.__new__(nn.Linear)
    nn.Module.__init__(linear)
    linear.in_features = int(weight.shape[1])
    linear.out_features = int(weight.shape[0])
    # Assignment re-registers the same Parameter objects and preserves any
    # ZeRO metadata attached to them.  Do not clone or allocate replacement
    # weights here.
    linear.weight = weight
    if bias is None:
        linear.register_parameter("bias", None)
    else:
        linear.bias = bias
    linear.train(module.training)
    return linear


def assert_no_selected_delta(
    model: nn.Module,
    *,
    wrapper_type: Optional[Type[nn.Module]] = None,
) -> None:
    """Raise if any module or registered parameter still exposes ``selected_delta``.

    Passing ``wrapper_type`` also verifies that no wrapper instance remains.
    The default intentionally does not import the training layers, making this
    assertion safe to use in CPU-only unit tests.
    """
    root = _model_root(model)
    offenders: List[str] = []
    for module_name, module in root.named_modules():
        label = module_name or "<root>"
        if hasattr(module, "selected_delta") or "selected_delta" in module._parameters:
            offenders.append(label)
        if wrapper_type is not None and isinstance(module, wrapper_type):
            offenders.append(f"{label} (wrapper)")

    for parameter_name, _ in root.named_parameters():
        if parameter_name.rsplit(".", 1)[-1] == "selected_delta":
            offenders.append(parameter_name)

    if offenders:
        unique = tuple(dict.fromkeys(offenders))
        raise RuntimeError(
            "Dynamic refresh left selected_delta state in the model: "
            + ", ".join(unique)
        )


def materialize_and_unwrap_channel_deltas(
    model: nn.Module,
    *,
    wrapper_type: Optional[Type[nn.Module]] = None,
    qkv_only: bool = True,
) -> MaterializeAndUnwrapResult:
    """Permanently merge active selected columns and remove all channel wrappers.

    For every matching ``LinearLayerChannelDelta``:

    1. ``weight[:, index_tensor]`` is overwritten by its current effective
       selected columns;
    2. the wrapper is replaced by an ``nn.Linear``; and
    3. the replacement receives the *same* ``weight`` and ``bias`` Parameter
       objects, preserving parameter identity and the materialized weights.

    Args:
        model: Bare model, DataParallel-like wrapper, or DeepSpeed engine.
        wrapper_type: Optional injected class, useful for tests.  If omitted,
            imports the project's ``LinearLayerChannelDelta`` lazily.
        qkv_only: Require every encountered wrapper to end in ``q_proj``,
            ``k_proj``, or ``v_proj``.  This prevents silently retaining an
            unexpected sparse module when the dynamic Q/K/V entry is used.

    The function does not recreate an optimizer.  Call it only after the
    previous optimizer is no longer used, then build the new sparse optimizer
    after fresh channel wrappers are attached.
    """
    root = _model_root(model)
    resolved_wrapper_type = _resolve_wrapper_type(wrapper_type)
    pending = [
        (module_name, module)
        for module_name, module in root.named_modules()
        if isinstance(module, resolved_wrapper_type)
    ]

    materialized: List[MaterializedChannelDeltaModule] = []
    for module_name, module in pending:
        projection = module_name.rsplit(".", 1)[-1]
        if qkv_only and projection not in _QKV_NAMES:
            raise RuntimeError(
                "Dynamic full-space Q/K/V refresh encountered an unexpected "
                f"channel wrapper at {module_name!r}."
            )
        if not module_name:
            raise RuntimeError("Cannot unwrap a root LinearLayerChannelDelta module.")

        selected_indices = _materialize_selected_weight_columns(module)
        selected_parameter_count = int(module.selected_delta.numel())
        replacement = _linear_using_same_parameters(module)
        parent, child_name = _parent_and_child_name(root, module_name)
        _replace_child_module(parent, child_name, replacement)
        materialized.append(
            MaterializedChannelDeltaModule(
                module_name=module_name,
                selected_channel_indices=selected_indices,
                selected_parameter_count=selected_parameter_count,
            )
        )

    assert_no_selected_delta(root, wrapper_type=resolved_wrapper_type)
    return MaterializeAndUnwrapResult(modules=tuple(materialized))


def clone_weight_snapshots(
    weights: Mapping[MatrixKey, torch.Tensor],
    *,
    dtype: torch.dtype = torch.float32,
    device: Union[str, torch.device] = "cpu",
) -> Dict[MatrixKey, torch.Tensor]:
    """Return detached, independent snapshots keyed by Q/K/V matrix key.

    This pure mapping helper is useful when a caller already knows how to read
    full ZeRO parameters.  It never mutates the source mapping or tensors.
    """
    snapshots: Dict[MatrixKey, torch.Tensor] = {}
    for key, weight in weights.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError(f"Invalid matrix key {key!r}; expected (name, layer).")
        if not torch.is_tensor(weight) or weight.ndim != 2:
            raise ValueError(f"Weight snapshot for {key!r} must be a rank-2 tensor.")
        canonical_key = (str(key[0]), int(key[1]))
        if canonical_key in snapshots:
            raise ValueError(f"Duplicate matrix key after normalization: {canonical_key!r}.")
        snapshots[canonical_key] = weight.detach().to(
            device=device,
            dtype=dtype,
        ).clone()
    return snapshots


def _resolve_qkv_restore_targets(
    model: nn.Module,
    *,
    target_module_names: Optional[Sequence[str]],
    target_layer_range: Optional[Tuple[int, Optional[int]]],
) -> Dict[MatrixKey, nn.Parameter]:
    """Find exactly the dense Q/K/V weight Parameters a probe may restore."""
    if target_module_names is None:
        module_names = set(_QKV_NAMES)
    else:
        if isinstance(target_module_names, str):
            raise TypeError(
                "target_module_names must be a collection of Q/K/V module names, "
                "not a single string."
            )
        module_names = {str(name) for name in target_module_names}
    if not module_names:
        raise ValueError("target_module_names must contain at least one Q/K/V projection.")
    invalid_module_names = sorted(module_names.difference(_QKV_NAMES))
    if invalid_module_names:
        raise ValueError(
            "Dense probe restoration only supports q_proj, k_proj, and v_proj; "
            f"received {invalid_module_names}."
        )

    if target_layer_range is None:
        start_layer = 0
        end_layer = None
    else:
        if len(target_layer_range) != 2:
            raise ValueError("target_layer_range must be a (start, end) tuple.")
        start_layer = int(target_layer_range[0])
        end_value = target_layer_range[1]
        end_layer = None if end_value is None else int(end_value)
        if start_layer < 0 or (end_layer is not None and end_layer <= start_layer):
            raise ValueError(f"Invalid target_layer_range={target_layer_range!r}.")

    targets: Dict[MatrixKey, nn.Parameter] = {}
    root = _model_root(model)
    for parameter_name, parameter in root.named_parameters():
        module_path, separator, leaf_name = parameter_name.rpartition(".")
        if not separator or leaf_name != "weight":
            continue
        matrix_key = matrix_key_from_qkv_module_name(module_path)
        if matrix_key is None:
            continue
        projection, layer_index = matrix_key
        if projection not in module_names:
            continue
        if layer_index < start_layer or (
            end_layer is not None and layer_index >= end_layer
        ):
            continue
        if parameter.ndim != 2:
            raise TypeError(
                f"Q/K/V weight {parameter_name!r} must be rank 2, got "
                f"shape={tuple(parameter.shape)}."
            )
        if matrix_key in targets:
            raise ValueError(f"Duplicate Q/K/V weight parameter for {matrix_key!r}.")
        targets[matrix_key] = parameter

    if not targets:
        raise RuntimeError("No Q/K/V weight parameters matched the restore filters.")
    return dict(sorted(targets.items(), key=lambda item: (item[0][1], item[0][0])))


def restore_qkv_weight_snapshots(
    model: nn.Module,
    snapshots: Mapping[MatrixKey, torch.Tensor],
    *,
    target_module_names: Optional[Sequence[str]] = None,
    target_layer_range: Optional[Tuple[int, Optional[int]]] = None,
) -> Tuple[MatrixKey, ...]:
    """Restore dense Q/K/V weights after a temporary probe, exactly by key.

    The caller captures ``snapshots`` immediately before temporarily unfreezing
    Q/K/V for a probe.  This helper validates *all* target keys and shapes
    before it writes any Parameter, then copies the CPU fp32 snapshots into
    the live parameter dtype/device under ``torch.no_grad``.  It deliberately
    does not recreate an optimizer: dense-probe optimizer state is disposable
    and the caller must build a fresh sparse optimizer after restoration.

    The helper reads direct model Parameters rather than a DeepSpeed fp32
    master mapping.  That is required after materializing sparse columns,
    whose direct bf16/fp16 model weights are authoritative for dynamic
    refreshes.

    Returns:
        Restored ``(projection, layer)`` keys in deterministic layer/projection
        order.
    """
    expected = _resolve_qkv_restore_targets(
        model,
        target_module_names=target_module_names,
        target_layer_range=target_layer_range,
    )
    checked_snapshots = clone_weight_snapshots(
        snapshots,
        dtype=torch.float32,
        device="cpu",
    )
    expected_keys = set(expected)
    snapshot_keys = set(checked_snapshots)
    missing = sorted(expected_keys.difference(snapshot_keys), key=lambda key: (key[1], key[0]))
    unexpected = sorted(snapshot_keys.difference(expected_keys), key=lambda key: (key[1], key[0]))
    if missing or unexpected:
        raise ValueError(
            "Q/K/V restore snapshots must exactly match filtered model weights; "
            f"missing={missing}, unexpected={unexpected}."
        )

    # Validate every tensor before changing any live Parameter.  A malformed
    # snapshot must not leave a partially restored model behind.
    for matrix_key, parameter in expected.items():
        snapshot = checked_snapshots[matrix_key]
        if tuple(snapshot.shape) != tuple(parameter.shape):
            raise ValueError(
                f"Q/K/V restore shape mismatch for {matrix_key}: snapshot="
                f"{tuple(snapshot.shape)}, parameter={tuple(parameter.shape)}."
            )

    with torch.no_grad():
        for matrix_key, parameter in expected.items():
            snapshot = checked_snapshots[matrix_key]
            parameter.copy_(
                snapshot.to(device=parameter.device, dtype=parameter.dtype)
            )
    return tuple(expected)


def capture_probe_rng_state() -> ProbeRngState:
    """Capture process RNG state before a non-destructive dense Q/K/V probe."""
    numpy_state = None
    if _numpy is not None:
        raw_numpy_state = _numpy.random.get_state()
        # ``get_state`` includes a mutable ndarray.  Clone it so later random
        # draws cannot alias and mutate the saved probe boundary state.
        numpy_state = (
            raw_numpy_state[0],
            raw_numpy_state[1].copy(),
            *raw_numpy_state[2:],
        )
    cuda_states: Optional[Tuple[torch.Tensor, ...]] = None
    if torch.cuda.is_available():
        cuda_states = tuple(
            state.detach().to(device="cpu").clone()
            for state in torch.cuda.get_rng_state_all()
        )
    return ProbeRngState(
        python_state=random.getstate(),
        numpy_state=numpy_state,
        torch_cpu_state=torch.random.get_rng_state().detach().cpu().clone(),
        torch_cuda_states=cuda_states,
    )


def restore_probe_rng_state(state: ProbeRngState) -> None:
    """Restore a state produced by :func:`capture_probe_rng_state`.

    Restoring CUDA state on a host with a different number of visible devices
    is rejected rather than silently replaying only a subset of the probe's
    RNG stream.
    """
    if not isinstance(state, ProbeRngState):
        raise TypeError("state must be a ProbeRngState returned by capture_probe_rng_state.")
    if not torch.is_tensor(state.torch_cpu_state):
        raise TypeError("ProbeRngState.torch_cpu_state must be a tensor.")

    random.setstate(state.python_state)
    if state.numpy_state is not None:
        if _numpy is None:
            raise RuntimeError(
                "Cannot restore NumPy probe RNG state because NumPy is unavailable."
            )
        _numpy.random.set_state(state.numpy_state)
    torch.random.set_rng_state(state.torch_cpu_state.detach().cpu())

    if state.torch_cuda_states is None:
        return
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Cannot restore CUDA probe RNG state because CUDA is unavailable."
        )
    device_count = torch.cuda.device_count()
    if len(state.torch_cuda_states) != device_count:
        raise RuntimeError(
            "Cannot restore CUDA probe RNG state with a different visible-device "
            f"count: saved={len(state.torch_cuda_states)}, current={device_count}."
        )
    torch.cuda.set_rng_state_all(
        [rng_state.detach().cpu() for rng_state in state.torch_cuda_states]
    )


def phase_weight_deltas(
    phase_start_weights: Mapping[MatrixKey, torch.Tensor],
    phase_end_weights: Mapping[MatrixKey, torch.Tensor],
    *,
    dtype: torch.dtype = torch.float32,
) -> Dict[MatrixKey, torch.Tensor]:
    """Compute the SVD target for one sparse phase: ``W_end - W_start``.

    The keys and tensor shapes must match exactly.  Inputs are not mutated;
    returned deltas are detached CPU tensors matching ``dtype``.  Call this after materializing all old
    ``selected_delta`` columns into the base model.
    """
    start = clone_weight_snapshots(phase_start_weights, dtype=dtype, device="cpu")
    end = clone_weight_snapshots(phase_end_weights, dtype=dtype, device="cpu")
    start_keys = set(start)
    end_keys = set(end)
    if start_keys != end_keys:
        missing_end = sorted(start_keys.difference(end_keys), key=lambda key: (key[1], key[0]))
        missing_start = sorted(end_keys.difference(start_keys), key=lambda key: (key[1], key[0]))
        raise ValueError(
            "Phase snapshots must contain identical matrix keys; "
            f"missing from end={missing_end}, missing from start={missing_start}."
        )

    deltas: Dict[MatrixKey, torch.Tensor] = {}
    for matrix_key in sorted(start, key=lambda key: (key[1], key[0])):
        start_weight = start[matrix_key]
        end_weight = end[matrix_key]
        if tuple(start_weight.shape) != tuple(end_weight.shape):
            raise ValueError(
                f"Phase snapshot shape mismatch for {matrix_key}: "
                f"start={tuple(start_weight.shape)}, end={tuple(end_weight.shape)}."
            )
        deltas[matrix_key] = end_weight - start_weight
    return deltas


def snapshot_qkv_weights(
    model: nn.Module,
    *,
    target_layer_range: Optional[Tuple[int, Optional[int]]] = None,
    weight_reader: Optional[Callable[[nn.Parameter], torch.Tensor]] = None,
    dtype: torch.dtype = torch.float32,
) -> Dict[MatrixKey, torch.Tensor]:
    """Snapshot dense Q/K/V weights for a forthcoming or completed phase.

    ``weight_reader`` can reconstruct a full ZeRO parameter and should return
    a tensor for one Parameter.  Its default reads the local parameter.  For a
    dynamic phase boundary, call :func:`materialize_and_unwrap_channel_deltas`
    first so the snapshot represents the actual dense effective model.
    """
    root = _model_root(model)
    if target_layer_range is not None:
        if len(target_layer_range) != 2:
            raise ValueError("target_layer_range must be a (start, end) tuple.")
        start_layer = int(target_layer_range[0])
        end_layer = target_layer_range[1]
        end_layer = None if end_layer is None else int(end_layer)
        if start_layer < 0 or (end_layer is not None and end_layer <= start_layer):
            raise ValueError(f"Invalid target_layer_range={target_layer_range!r}.")
    else:
        start_layer = 0
        end_layer = None

    snapshots: Dict[MatrixKey, torch.Tensor] = {}
    for module_name, module in root.named_modules():
        matrix_key = matrix_key_from_qkv_module_name(module_name)
        if matrix_key is None:
            continue
        projection, layer_index = matrix_key
        del projection  # Makes the intended key layout explicit above.
        if layer_index < start_layer or (end_layer is not None and layer_index >= end_layer):
            continue
        weight = getattr(module, "weight", None)
        if not isinstance(weight, nn.Parameter) or weight.ndim != 2:
            raise TypeError(
                f"Q/K/V module {module_name!r} must expose a rank-2 weight Parameter."
            )
        if matrix_key in snapshots:
            raise ValueError(f"Duplicate Q/K/V matrix key: {matrix_key!r}.")
        full_weight = weight if weight_reader is None else weight_reader(weight)
        if not torch.is_tensor(full_weight) or full_weight.ndim != 2:
            raise TypeError(
                f"weight_reader returned a non-rank-2 tensor for {matrix_key!r}."
            )
        snapshots[matrix_key] = full_weight.detach().to(
            device="cpu",
            dtype=dtype,
        ).clone()

    if not snapshots:
        raise RuntimeError("No Q/K/V weight matrices were found for the requested range.")
    return snapshots


def _validate_finite_nonnegative(value: float, description: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{description} must be finite and non-negative.")
    return result


class AbsolutePositionRestartScheduler:
    """Restart a new optimizer while retaining the original sparse LR timeline.

    This is intentionally a small scheduler protocol rather than a subclass
    of PyTorch's private scheduler implementation.  It provides the methods
    DeepSpeed and standard PyTorch callers expect: ``step()``, ``state_dict``,
    ``load_state_dict()``, ``get_last_lr()``, and ``get_lr()``.

    Args:
        optimizer: Newly-created optimizer whose state must start empty.
        absolute_lr_multiplier: ``m(absolute_sparse_step)`` for the no-refresh
            sparse schedule.  It may return one scalar shared by all groups or
            one multiplier per parameter group.
        restart_absolute_step: Completed sparse optimizer updates immediately
            before this phase starts.  At this point the rebuilt optimizer has
            local update ``q=0`` and LR zero.
        warmup_steps: Local zero-to-reference ramp length; defaults to 50.
        base_lrs: Optional unscaled LR for every parameter group.  By default
            the newly-created optimizer's group LRs are captured, preserving
            Q/K or decay/no-decay group ratios.

    Call ``step()`` exactly once after each successful optimizer update.  The
    first call uses ``q=1``; call construction itself applies ``q=0``.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        absolute_lr_multiplier: AbsoluteLrMultiplier,
        *,
        restart_absolute_step: int,
        warmup_steps: int = 50,
        base_lrs: Optional[Sequence[float]] = None,
    ) -> None:
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a torch.optim.Optimizer.")
        if not callable(absolute_lr_multiplier):
            raise TypeError("absolute_lr_multiplier must be callable.")
        if not optimizer.param_groups:
            raise ValueError("optimizer must contain at least one parameter group.")

        self.optimizer = optimizer
        self.absolute_lr_multiplier = absolute_lr_multiplier
        self.restart_absolute_step = _require_nonnegative_integral(
            restart_absolute_step,
            "restart_absolute_step",
        )
        self.warmup_steps = _require_nonnegative_integral(warmup_steps, "warmup_steps")
        if self.warmup_steps <= 0:
            raise ValueError("warmup_steps must be positive for a restart warm-up.")

        if base_lrs is None:
            resolved_base_lrs = [
                group.get("initial_lr", group.get("lr"))
                for group in optimizer.param_groups
            ]
        else:
            resolved_base_lrs = list(base_lrs)
        if len(resolved_base_lrs) != len(optimizer.param_groups):
            raise ValueError(
                "base_lrs must provide exactly one learning rate per optimizer group."
            )
        self.base_lrs = tuple(
            _validate_finite_nonnegative(value, f"base_lrs[{index}]")
            for index, value in enumerate(resolved_base_lrs)
        )
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["initial_lr"] = base_lr

        self.local_step = 0
        self.last_epoch = 0
        self._last_lr: List[float] = []
        self._apply_local_step(0)

    @property
    def absolute_step(self) -> int:
        """Absolute sparse schedule position represented by the current LR."""
        return self.restart_absolute_step + self.local_step

    def _multipliers_at(self, absolute_step: int) -> Tuple[float, ...]:
        value = self.absolute_lr_multiplier(int(absolute_step))
        if isinstance(value, numbers.Real):
            multipliers = (float(value),) * len(self.base_lrs)
        else:
            try:
                multipliers = tuple(float(item) for item in value)
            except TypeError as error:
                raise TypeError(
                    "absolute_lr_multiplier must return a scalar or one value "
                    "per optimizer group."
                ) from error
            if len(multipliers) != len(self.base_lrs):
                raise ValueError(
                    "absolute_lr_multiplier returned an unexpected number of "
                    f"group multipliers: expected {len(self.base_lrs)}, "
                    f"received {len(multipliers)}."
                )
        return tuple(
            _validate_finite_nonnegative(
                multiplier,
                f"absolute_lr_multiplier({absolute_step})",
            )
            for multiplier in multipliers
        )

    def lrs_for_local_step(self, local_step: int) -> List[float]:
        """Return the exact per-group LR vector for local update ``q``.

        This method has no side effects and is convenient for regression tests
        of the boundary equation at ``q=0``, ``q=50``, and ``q=51``.
        """
        q = _require_nonnegative_integral(local_step, "local_step")
        if q <= self.warmup_steps:
            target_multipliers = self._multipliers_at(
                self.restart_absolute_step + self.warmup_steps
            )
            ramp = q / self.warmup_steps
            return [
                base_lr * target_multiplier * ramp
                for base_lr, target_multiplier in zip(
                    self.base_lrs,
                    target_multipliers,
                )
            ]

        multipliers = self._multipliers_at(self.restart_absolute_step + q)
        return [
            base_lr * multiplier
            for base_lr, multiplier in zip(self.base_lrs, multipliers)
        ]

    def _apply_local_step(self, local_step: int) -> List[float]:
        lrs = self.lrs_for_local_step(local_step)
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group["lr"] = lr
        self._last_lr = list(lrs)
        return list(lrs)

    def step(self, epoch: Optional[int] = None) -> List[float]:
        """Advance one local sparse update and set the corresponding LRs.

        ``epoch`` follows PyTorch scheduler conventions and is interpreted as
        an explicit local update index.  It is mainly useful for restoring an
        externally managed training loop; regular callers should omit it.
        """
        if epoch is None:
            next_local_step = self.local_step + 1
        else:
            next_local_step = _require_nonnegative_integral(epoch, "epoch")
        self.local_step = next_local_step
        self.last_epoch = next_local_step
        return self._apply_local_step(next_local_step)

    def get_last_lr(self) -> List[float]:
        """Return the LR vector currently installed on the optimizer."""
        return list(self._last_lr)

    def get_lr(self) -> List[float]:
        """PyTorch-compatible alias for the LR vector at the current local step."""
        return self.lrs_for_local_step(self.local_step)

    def state_dict(self) -> Dict[str, object]:
        """Serialize restart position without trying to serialize the callback."""
        return {
            "restart_absolute_step": self.restart_absolute_step,
            "warmup_steps": self.warmup_steps,
            "base_lrs": list(self.base_lrs),
            "local_step": self.local_step,
            "last_epoch": self.last_epoch,
            "last_lr": list(self._last_lr),
        }

    def load_state_dict(self, state_dict: Mapping[str, object]) -> None:
        """Restore local progress and immediately reapply its LR vector."""
        if not isinstance(state_dict, Mapping):
            raise TypeError("state_dict must be a mapping.")
        expected_restart = _require_nonnegative_integral(
            state_dict.get("restart_absolute_step", self.restart_absolute_step),
            "state_dict.restart_absolute_step",
        )
        expected_warmup = _require_nonnegative_integral(
            state_dict.get("warmup_steps", self.warmup_steps),
            "state_dict.warmup_steps",
        )
        if expected_restart != self.restart_absolute_step:
            raise ValueError(
                "Cannot load a restart scheduler state from a different "
                "absolute restart position."
            )
        if expected_warmup != self.warmup_steps:
            raise ValueError(
                "Cannot load a restart scheduler state with different warmup_steps."
            )
        saved_base_lrs = tuple(float(value) for value in state_dict.get("base_lrs", self.base_lrs))
        if len(saved_base_lrs) != len(self.base_lrs) or any(
            not math.isclose(current, saved, rel_tol=0.0, abs_tol=0.0)
            for current, saved in zip(self.base_lrs, saved_base_lrs)
        ):
            raise ValueError("Cannot load a restart scheduler state with different base_lrs.")
        local_step = _require_nonnegative_integral(
            state_dict.get("local_step", 0),
            "state_dict.local_step",
        )
        self.local_step = local_step
        self.last_epoch = local_step
        self._apply_local_step(local_step)


__all__ = [
    "AbsolutePositionRestartScheduler",
    "AbsoluteLrMultiplier",
    "DenseProbeSamplePlan",
    "MaterializeAndUnwrapResult",
    "MaterializedChannelDeltaModule",
    "MatrixKey",
    "ProbeRngState",
    "RefreshSchedule",
    "assert_no_selected_delta",
    "build_dense_probe_sample_plan",
    "build_refresh_boundaries",
    "capture_probe_rng_state",
    "clone_weight_snapshots",
    "materialize_and_unwrap_channel_deltas",
    "matrix_key_from_qkv_module_name",
    "phase_weight_deltas",
    "restore_probe_rng_state",
    "restore_qkv_weight_snapshots",
    "snapshot_qkv_weights",
]
