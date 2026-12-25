"""Activation-aware full-space SVD channel forward selection.

This module implements the calibration and selection portion of the
activation-aware SVD method without importing DeepSpeed.  It deliberately
does *not* build a ``d_in x d_in`` covariance matrix.  For a target linear
matrix with truncated update ``Delta W ~= U diag(s) Vh``, it selects input
channels that reconstruct

    Z = X V diag(s)

using ridge-regularized multi-output forward selection.  At selection step
``t`` only the covariance rows of the already selected channels are stored.

Typical usage from a training entry point is::

    cache = LayerActivationCache(cache_dir=..., cache_dtype=torch.float32)
    collector = FullSpaceCalibrationCollector(target_delta_svd, cache)

    # A q_proj forward-pre-hook calls this once for each target layer.  The
    # attention mask removes padding before either caching or accumulation.
    collector.update(layer_index, q_proj_input, attention_mask)

    # Every distributed rank calls finalize with the same reduce callback.
    calibration = collector.finalize(reduce_sum=reduce_sum)

    # Every rank calls this too.  The cache-backed covariance rows are
    # all-reduced in the same deterministic order, so selection is identical
    # on all ranks.  A trainer may broadcast rank-0's result as an additional
    # consistency check after this call.
    results = select_fullspace_channels(
        calibration, cache, channels_per_matrix=64, reduce_sum=reduce_sum)

``reduce_sum`` is optional.  It accepts a tensor containing a local sum and
returns its global sum; an in-place callback returning ``None`` is also
accepted.  Keeping it as a callback makes the helper independent of the
process-group backend.  For NCCL, a caller normally copies the CPU statistic
to the current CUDA device, all-reduces it, and copies it back.

The cache preserves one canonical activation representation.  The collector
accumulates B, g, and target energy from that same representation, which
avoids an accidental mismatch between first-pass statistics and later
covariance rows.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import torch


MatrixKey = Tuple[str, int]
ReduceSum = Callable[[torch.Tensor], Optional[torch.Tensor]]
CovarianceRows = Callable[[Sequence[int]], torch.Tensor]

_CACHE_VERSION = 1
_DEFAULT_EPS = 1e-12


def _matrix_key_sort_key(key: MatrixKey) -> Tuple[int, str]:
    return int(key[1]), str(key[0])


def _as_matrix_key(key: object) -> MatrixKey:
    if not isinstance(key, tuple) or len(key) != 2:
        raise ValueError(
            "SVD matrix keys must be (module_name, layer_index) tuples; "
            f"received {key!r}."
        )
    return str(key[0]), int(key[1])


def _dtype_to_name(dtype: torch.dtype) -> str:
    name = str(dtype)
    if not name.startswith("torch."):
        raise ValueError(f"Unsupported torch dtype representation: {dtype!r}")
    return name[len("torch."):]


def _dtype_from_name(name: str) -> torch.dtype:
    dtype = getattr(torch, str(name), None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unknown dtype stored in activation cache: {name!r}")
    return dtype


def _load_tensor(path: Path) -> torch.Tensor:
    """Load a tensor across supported PyTorch versions."""
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"Activation cache chunk {path} does not contain a tensor.")
    return value


def _atomic_json_dump(path: Path, value: Mapping[str, object]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
    os.replace(temporary_path, path)


def _reduce_sum(value: torch.Tensor, reduce_sum: Optional[ReduceSum]) -> torch.Tensor:
    """Apply an optional all-reduce callback without mutating caller state."""
    local_value = value.detach().clone()
    if reduce_sum is None or local_value.numel() == 0:
        return local_value

    reduced = reduce_sum(local_value)
    if reduced is None:
        reduced = local_value
    if not isinstance(reduced, torch.Tensor):
        raise TypeError("reduce_sum must return a tensor or mutate its tensor in place.")
    if tuple(reduced.shape) != tuple(value.shape):
        raise ValueError(
            "reduce_sum changed a statistic shape: expected "
            f"{tuple(value.shape)}, got {tuple(reduced.shape)}."
        )
    return reduced.detach().to(device="cpu", dtype=value.dtype).contiguous()


def _triangular_solve(lower: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Compatibility wrapper for a lower-triangular solve."""
    try:
        return torch.linalg.solve_triangular(lower, rhs, upper=False)
    except AttributeError:
        return torch.triangular_solve(rhs, lower, upper=False)[0]


def _flatten_valid_tokens(
    activation: torch.Tensor,
    token_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Flatten ``[..., d]`` activations and optionally remove padded tokens."""
    if not isinstance(activation, torch.Tensor):
        raise TypeError("activation must be a torch.Tensor.")
    if activation.ndim < 2:
        raise ValueError(
            "activation must have at least token and hidden dimensions; "
            f"got shape {tuple(activation.shape)}."
        )

    hidden_size = int(activation.shape[-1])
    flattened = activation.detach().reshape(-1, hidden_size)
    if token_mask is None:
        return flattened

    mask = token_mask.detach()
    expected_shape = tuple(activation.shape[:-1])
    if tuple(mask.shape) != expected_shape:
        if mask.numel() != flattened.shape[0]:
            raise ValueError(
                "token_mask must match activation leading dimensions or have "
                f"one entry per flattened token; activation={tuple(activation.shape)}, "
                f"mask={tuple(mask.shape)}."
            )
        mask = mask.reshape(-1)
    else:
        mask = mask.reshape(-1)

    if mask.device != flattened.device:
        mask = mask.to(flattened.device)
    return flattened[mask.to(dtype=torch.bool)]


@dataclass
class _CachedLayerState:
    hidden_size: int
    token_count: int = 0
    chunks: List[Union[torch.Tensor, Path]] = field(default_factory=list)


class LayerActivationCache:
    """Local valid-token activation cache, in RAM or in portable ``.pt`` chunks.

    The cache is intentionally local to a rank.  Distributed covariance rows
    are formed by all-reducing local row sums, never by gathering activations.

    Args:
        cache_dir: When ``None``, retain chunks in host memory.  Otherwise,
            write chunks and a manifest under this new directory.
        cache_dtype: Canonical representation used both for cache contents and
            first-pass statistics.  ``float32`` is the strict/default mode.
        max_chunk_tokens: Maximum number of valid tokens per stored chunk.

    Existing on-disk caches are opened with :meth:`open_existing`; the normal
    constructor refuses a nonempty directory to prevent accidental reuse of a
    calibration set from a different run.
    """

    def __init__(
        self,
        cache_dir: Optional[Union[str, Path]] = None,
        *,
        cache_dtype: torch.dtype = torch.float32,
        max_chunk_tokens: int = 4096,
    ) -> None:
        if not isinstance(cache_dtype, torch.dtype):
            raise TypeError("cache_dtype must be a torch.dtype.")
        if max_chunk_tokens <= 0:
            raise ValueError("max_chunk_tokens must be positive.")

        self.cache_dtype = cache_dtype
        self.max_chunk_tokens = int(max_chunk_tokens)
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._layers: Dict[int, _CachedLayerState] = {}
        self._read_only = False

        if self._cache_dir is not None:
            if self._cache_dir.exists() and any(self._cache_dir.iterdir()):
                raise FileExistsError(
                    f"Activation cache directory is not empty: {self._cache_dir}. "
                    "Use LayerActivationCache.open_existing() to read it."
                )
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._write_manifest()

    @classmethod
    def open_existing(cls, cache_dir: Union[str, Path]) -> "LayerActivationCache":
        """Open a previously completed disk cache for read-only iteration."""
        root = Path(cache_dir)
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Activation cache manifest not found: {manifest_path}")

        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if int(manifest.get("version", -1)) != _CACHE_VERSION:
            raise ValueError(
                f"Unsupported activation cache version in {manifest_path}: "
                f"{manifest.get('version')!r}."
            )

        instance = cls.__new__(cls)
        instance.cache_dtype = _dtype_from_name(manifest["cache_dtype"])
        instance.max_chunk_tokens = int(manifest["max_chunk_tokens"])
        instance._cache_dir = root
        instance._layers = {}
        instance._read_only = True

        for layer_name, serialized in manifest.get("layers", {}).items():
            layer_index = int(layer_name)
            if not isinstance(serialized, dict):
                raise ValueError(f"Invalid layer metadata in {manifest_path}: {layer_name!r}")
            paths = [root / relative for relative in serialized.get("chunks", [])]
            for path in paths:
                if not path.is_file():
                    raise FileNotFoundError(f"Activation cache chunk missing: {path}")
            instance._layers[layer_index] = _CachedLayerState(
                hidden_size=int(serialized["hidden_size"]),
                token_count=int(serialized["token_count"]),
                chunks=paths,
            )
        return instance

    @property
    def cache_dir(self) -> Optional[Path]:
        return self._cache_dir

    @property
    def layer_indices(self) -> Tuple[int, ...]:
        return tuple(sorted(self._layers))

    def token_count(self, layer_index: int) -> int:
        state = self._layers.get(int(layer_index))
        return 0 if state is None else int(state.token_count)

    def hidden_size(self, layer_index: int) -> int:
        state = self._layers.get(int(layer_index))
        if state is None:
            raise KeyError(f"No cached activation for layer {layer_index}.")
        return int(state.hidden_size)

    def prepare_tokens(
        self,
        activation: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return valid tokens in the cache's canonical dtype on input device."""
        tokens = _flatten_valid_tokens(activation, token_mask)
        return tokens.to(dtype=self.cache_dtype).contiguous()

    def append(
        self,
        layer_index: int,
        activation: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Cache valid tokens and return their canonical on-device tensor.

        Returning the canonical tensor lets a collector compute B/g/E from
        exactly the same values that later produce covariance rows.
        """
        tokens = self.prepare_tokens(activation, token_mask)
        self.append_prepared(layer_index, tokens)
        return tokens

    def append_prepared(self, layer_index: int, tokens: torch.Tensor) -> None:
        """Append a pre-filtered ``[tokens, hidden]`` canonical tensor."""
        if self._read_only:
            raise RuntimeError("Cannot append to an activation cache opened read-only.")
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2:
            raise ValueError("Prepared activation tokens must be a 2D tensor [tokens, hidden].")

        layer_index = int(layer_index)
        hidden_size = int(tokens.shape[1])
        state = self._layers.get(layer_index)
        if state is None:
            state = _CachedLayerState(hidden_size=hidden_size)
            self._layers[layer_index] = state
        elif state.hidden_size != hidden_size:
            raise ValueError(
                f"Layer {layer_index} cache hidden size changed from "
                f"{state.hidden_size} to {hidden_size}."
            )

        if tokens.shape[0] == 0:
            return

        tokens = tokens.detach().to(device="cpu", dtype=self.cache_dtype).contiguous()
        for chunk in tokens.split(self.max_chunk_tokens, dim=0):
            chunk = chunk.clone()
            if self._cache_dir is None:
                state.chunks.append(chunk)
            else:
                layer_dir = self._cache_dir / f"layer_{layer_index:05d}"
                layer_dir.mkdir(parents=True, exist_ok=True)
                chunk_name = f"chunk_{len(state.chunks):08d}.pt"
                destination = layer_dir / chunk_name
                temporary = destination.with_suffix(".pt.tmp")
                torch.save(chunk, temporary)
                os.replace(temporary, destination)
                state.chunks.append(destination)
            state.token_count += int(chunk.shape[0])

        if self._cache_dir is not None:
            self._write_manifest()

    def iter_chunks(
        self,
        layer_index: int,
        *,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Iterator[torch.Tensor]:
        """Iterate local cached chunks without materializing all activations."""
        state = self._layers.get(int(layer_index))
        if state is None:
            return
        target_dtype = self.cache_dtype if dtype is None else dtype
        for chunk_ref in state.chunks:
            chunk = _load_tensor(chunk_ref) if isinstance(chunk_ref, Path) else chunk_ref
            yield chunk.to(device=device, dtype=target_dtype)

    def _write_manifest(self) -> None:
        if self._cache_dir is None:
            return
        layers: Dict[str, object] = {}
        for layer_index, state in sorted(self._layers.items()):
            chunks: List[str] = []
            for chunk_ref in state.chunks:
                if not isinstance(chunk_ref, Path):
                    raise RuntimeError("Disk cache unexpectedly contains an in-memory chunk.")
                chunks.append(str(chunk_ref.relative_to(self._cache_dir)))
            layers[str(layer_index)] = {
                "hidden_size": state.hidden_size,
                "token_count": state.token_count,
                "chunks": chunks,
            }
        _atomic_json_dump(
            self._cache_dir / "manifest.json",
            {
                "version": _CACHE_VERSION,
                "cache_dtype": _dtype_to_name(self.cache_dtype),
                "max_chunk_tokens": self.max_chunk_tokens,
                "layers": layers,
            },
        )


@dataclass(frozen=True)
class MatrixCalibrationStatistics:
    """Normalized calibration statistics for one SVD target matrix."""

    matrix_key: MatrixKey
    b: torch.Tensor
    target_energy: float
    rank: int
    input_dim: int


@dataclass(frozen=True)
class LayerCalibrationStatistics:
    """Normalized activation statistics shared by Q/K/V in one layer."""

    layer_index: int
    g: torch.Tensor
    num_tokens: int
    input_dim: int


@dataclass(frozen=True)
class FullSpaceCalibration:
    """Global, normalized B/g/E statistics produced by calibration."""

    layers: Mapping[int, LayerCalibrationStatistics]
    matrices: Mapping[MatrixKey, MatrixCalibrationStatistics]

    def layer(self, layer_index: int) -> LayerCalibrationStatistics:
        try:
            return self.layers[int(layer_index)]
        except KeyError as exc:
            raise KeyError(f"No calibration statistics for layer {layer_index}.") from exc

    def matrix(self, matrix_key: MatrixKey) -> MatrixCalibrationStatistics:
        matrix_key = _as_matrix_key(matrix_key)
        try:
            return self.matrices[matrix_key]
        except KeyError as exc:
            raise KeyError(f"No calibration statistics for matrix {matrix_key}.") from exc


@dataclass(frozen=True)
class _SVDTarget:
    matrix_key: MatrixKey
    layer_index: int
    rank: int
    input_dim: int
    right_factor: torch.Tensor


def _build_svd_targets(
    target_delta_svd: Mapping[MatrixKey, Mapping[str, object]],
) -> Dict[MatrixKey, _SVDTarget]:
    """Extract ``V diag(s)`` factors from existing SVD metadata."""
    targets: Dict[MatrixKey, _SVDTarget] = {}
    layer_input_dims: Dict[int, int] = {}

    for raw_key in sorted(target_delta_svd, key=lambda item: _matrix_key_sort_key(_as_matrix_key(item))):
        matrix_key = _as_matrix_key(raw_key)
        info = target_delta_svd[raw_key]
        if not isinstance(info, Mapping):
            raise TypeError(f"SVD metadata for {matrix_key} must be a mapping.")
        shape = info.get("shape")
        if shape is None or len(shape) != 2:
            raise ValueError(f"Invalid SVD shape for {matrix_key}: {shape!r}.")
        input_dim = int(shape[1])
        rank = int(info.get("rank", 0))
        if rank < 0:
            raise ValueError(f"SVD rank for {matrix_key} must be non-negative.")

        previous_dim = layer_input_dims.setdefault(matrix_key[1], input_dim)
        if previous_dim != input_dim:
            raise ValueError(
                f"Layer {matrix_key[1]} has inconsistent Q/K/V input dimensions: "
                f"{previous_dim} and {input_dim}."
            )

        if rank == 0:
            right_factor = torch.empty((input_dim, 0), dtype=torch.float32)
        else:
            if "s" not in info or "vh" not in info:
                raise ValueError(
                    f"SVD metadata for {matrix_key} has rank {rank} but lacks s/vh factors."
                )
            singular_values = torch.as_tensor(info["s"]).detach().to(
                device="cpu", dtype=torch.float32
            )[:rank]
            vh = torch.as_tensor(info["vh"]).detach().to(
                device="cpu", dtype=torch.float32
            )[:rank, :]
            if singular_values.numel() != rank or vh.shape != (rank, input_dim):
                raise ValueError(
                    f"Invalid truncated SVD factors for {matrix_key}: "
                    f"s={tuple(singular_values.shape)}, vh={tuple(vh.shape)}, "
                    f"expected ({rank},) and ({rank}, {input_dim})."
                )
            # Z = X @ (V diag(s)); vh.T is V.
            right_factor = (vh.transpose(0, 1) * singular_values.unsqueeze(0)).contiguous()

        targets[matrix_key] = _SVDTarget(
            matrix_key=matrix_key,
            layer_index=matrix_key[1],
            rank=rank,
            input_dim=input_dim,
            right_factor=right_factor,
        )
    return targets


class FullSpaceCalibrationCollector:
    """Stream B/g/E while storing local calibration inputs once per layer.

    ``update`` is intended to be called from exactly one shared-input hook per
    target layer, normally the layer's ``q_proj`` forward-pre-hook.  It caches
    valid tokens before calculating statistics.  Consequently all later rows
    use the identical canonical activation representation.
    """

    def __init__(
        self,
        target_delta_svd: Mapping[MatrixKey, Mapping[str, object]],
        activation_cache: LayerActivationCache,
        *,
        statistics_dtype: torch.dtype = torch.float32,
        compute_device: Optional[Union[str, torch.device]] = None,
        statistics_chunk_tokens: int = 2048,
    ) -> None:
        if not isinstance(statistics_dtype, torch.dtype):
            raise TypeError("statistics_dtype must be a torch.dtype.")
        if statistics_chunk_tokens <= 0:
            raise ValueError("statistics_chunk_tokens must be positive.")

        self.activation_cache = activation_cache
        self.statistics_dtype = statistics_dtype
        self.compute_device = compute_device
        self.statistics_chunk_tokens = int(statistics_chunk_tokens)
        self._targets = _build_svd_targets(target_delta_svd)
        self._targets_by_layer: Dict[int, List[_SVDTarget]] = defaultdict(list)
        self._sum_g: Dict[int, torch.Tensor] = {}
        self._sum_b: Dict[MatrixKey, torch.Tensor] = {}
        self._sum_energy: Dict[MatrixKey, torch.Tensor] = {}
        self._num_tokens: Dict[int, int] = {}

        for target in self._targets.values():
            self._targets_by_layer[target.layer_index].append(target)
            self._sum_g.setdefault(
                target.layer_index,
                torch.zeros(target.input_dim, dtype=statistics_dtype, device="cpu"),
            )
            self._num_tokens.setdefault(target.layer_index, 0)
            self._sum_b[target.matrix_key] = torch.zeros(
                (target.rank, target.input_dim), dtype=statistics_dtype, device="cpu"
            )
            self._sum_energy[target.matrix_key] = torch.zeros(
                (), dtype=statistics_dtype, device="cpu"
            )

    @property
    def target_layer_indices(self) -> Tuple[int, ...]:
        return tuple(sorted(self._targets_by_layer))

    def update(
        self,
        layer_index: int,
        activation: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
    ) -> int:
        """Cache a layer input and add its local B/g/E contribution.

        Args:
            layer_index: Transformer layer associated with the shared Q/K/V
                input activation.
            activation: Tensor shaped ``[batch, sequence, d]`` or ``[tokens,d]``.
            token_mask: Optional valid-token mask matching activation leading
                dimensions, usually ``attention_mask``.

        Returns:
            Number of valid tokens consumed from this hook invocation.
        """
        layer_index = int(layer_index)
        targets = self._targets_by_layer.get(layer_index)
        if not targets:
            raise KeyError(f"Layer {layer_index} is not a configured SVD target layer.")

        canonical_tokens = self.activation_cache.append(
            layer_index, activation, token_mask
        )
        if canonical_tokens.ndim != 2 or canonical_tokens.shape[1] != targets[0].input_dim:
            raise ValueError(
                f"Layer {layer_index} activation has shape {tuple(canonical_tokens.shape)}; "
                f"expected [tokens, {targets[0].input_dim}]."
            )
        token_count = int(canonical_tokens.shape[0])
        if token_count == 0:
            return 0

        self._num_tokens[layer_index] += token_count
        for token_chunk in canonical_tokens.split(self.statistics_chunk_tokens, dim=0):
            compute_device = self.compute_device if self.compute_device is not None else token_chunk.device
            x = token_chunk.to(device=compute_device, dtype=self.statistics_dtype)
            self._sum_g[layer_index].add_(
                x.square().sum(dim=0).detach().to(device="cpu", dtype=self.statistics_dtype)
            )

            for target in targets:
                if target.rank == 0:
                    continue
                factor = target.right_factor.to(device=x.device, dtype=self.statistics_dtype)
                z = x.matmul(factor)
                self._sum_b[target.matrix_key].add_(
                    z.transpose(0, 1).matmul(x).detach().to(
                        device="cpu", dtype=self.statistics_dtype
                    )
                )
                self._sum_energy[target.matrix_key].add_(
                    z.square().sum().detach().to(device="cpu", dtype=self.statistics_dtype)
                )
        return token_count

    def finalize(self, reduce_sum: Optional[ReduceSum] = None) -> FullSpaceCalibration:
        """All-reduce local sums and return normalized global statistics.

        Every rank must invoke this method in the same target-layer/matrix
        order when ``reduce_sum`` performs collective communication.
        """
        layers: Dict[int, LayerCalibrationStatistics] = {}
        matrices: Dict[MatrixKey, MatrixCalibrationStatistics] = {}
        global_counts: Dict[int, int] = {}

        for layer_index in sorted(self._targets_by_layer):
            local_count = torch.tensor(
                [self._num_tokens[layer_index]], dtype=torch.float64, device="cpu"
            )
            global_count = int(round(float(_reduce_sum(local_count, reduce_sum).item())))
            if global_count <= 0:
                raise ValueError(
                    f"Calibration produced no valid tokens globally for layer {layer_index}."
                )
            global_counts[layer_index] = global_count
            global_g = _reduce_sum(self._sum_g[layer_index], reduce_sum) / global_count
            layers[layer_index] = LayerCalibrationStatistics(
                layer_index=layer_index,
                g=global_g.contiguous(),
                num_tokens=global_count,
                input_dim=int(global_g.numel()),
            )

        for matrix_key in sorted(self._targets, key=_matrix_key_sort_key):
            target = self._targets[matrix_key]
            count = global_counts[target.layer_index]
            global_b = _reduce_sum(self._sum_b[matrix_key], reduce_sum) / count
            global_energy = float(
                (_reduce_sum(self._sum_energy[matrix_key], reduce_sum) / count).item()
            )
            matrices[matrix_key] = MatrixCalibrationStatistics(
                matrix_key=matrix_key,
                b=global_b.contiguous(),
                target_energy=global_energy,
                rank=target.rank,
                input_dim=target.input_dim,
            )

        return FullSpaceCalibration(layers=layers, matrices=matrices)


class CachedCovarianceRows:
    """Compute only requested rows of ``G = X.T @ X / N`` from a local cache.

    Results are cached as CPU tensors.  A request for several indices performs
    a single streamed ``X[:, indices].T @ X`` operation per cached chunk and
    one optional all-reduce for the batch of rows.
    """

    def __init__(
        self,
        activation_cache: LayerActivationCache,
        layer_statistics: LayerCalibrationStatistics,
        *,
        reduce_sum: Optional[ReduceSum] = None,
        compute_dtype: torch.dtype = torch.float32,
        compute_device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        if not isinstance(compute_dtype, torch.dtype):
            raise TypeError("compute_dtype must be a torch.dtype.")
        if activation_cache.token_count(layer_statistics.layer_index) < 0:
            raise ValueError("Invalid negative activation cache token count.")
        if activation_cache.hidden_size(layer_statistics.layer_index) != layer_statistics.input_dim:
            raise ValueError(
                f"Cache hidden size for layer {layer_statistics.layer_index} does not "
                "match calibration statistics."
            )

        self.activation_cache = activation_cache
        self.layer_statistics = layer_statistics
        self.reduce_sum = reduce_sum
        self.compute_dtype = compute_dtype
        self.compute_device = compute_device
        self._rows: Dict[int, torch.Tensor] = {}

    @property
    def input_dim(self) -> int:
        return self.layer_statistics.input_dim

    @property
    def cached_indices(self) -> Tuple[int, ...]:
        return tuple(sorted(self._rows))

    def rows(self, indices: Sequence[int]) -> torch.Tensor:
        """Return requested normalized covariance rows in the requested order."""
        requested = [int(index) for index in indices]
        if not requested:
            return torch.empty((0, self.input_dim), dtype=self.compute_dtype)
        for index in requested:
            if index < 0 or index >= self.input_dim:
                raise IndexError(
                    f"Covariance channel index {index} is outside [0, {self.input_dim})."
                )

        missing: List[int] = []
        seen = set()
        for index in requested:
            if index not in self._rows and index not in seen:
                missing.append(index)
                seen.add(index)
        if missing:
            self._compute_missing_rows(missing)

        return torch.stack([self._rows[index] for index in requested], dim=0)

    def _compute_missing_rows(self, indices: Sequence[int]) -> None:
        # Keeping the order supplied by the deterministic group selector makes
        # collective call shapes/order identical on every rank.
        unique_indices = list(dict.fromkeys(int(index) for index in indices))
        device = self.compute_device
        if device is None:
            device = "cpu"
        local_rows = torch.zeros(
            (len(unique_indices), self.input_dim),
            dtype=self.compute_dtype,
            device=device,
        )
        index_tensor = torch.tensor(unique_indices, dtype=torch.long, device=device)

        local_count = 0
        for cached_chunk in self.activation_cache.iter_chunks(
            self.layer_statistics.layer_index,
            device=device,
            dtype=self.compute_dtype,
        ):
            local_count += int(cached_chunk.shape[0])
            local_rows.add_(cached_chunk.index_select(1, index_tensor).transpose(0, 1).matmul(cached_chunk))

        # The cache count is local, whereas layer_statistics.num_tokens is
        # global.  A mismatch is usually a hook/cache lifecycle bug and should
        # not be silently hidden by the all-reduce.
        expected_local_count = self.activation_cache.token_count(
            self.layer_statistics.layer_index
        )
        if local_count != expected_local_count:
            raise RuntimeError(
                f"Layer {self.layer_statistics.layer_index} cache iteration returned "
                f"{local_count} tokens but metadata reports {expected_local_count}."
            )

        global_rows = _reduce_sum(local_rows, self.reduce_sum)
        normalized_rows = (global_rows / self.layer_statistics.num_tokens).to(
            device="cpu", dtype=self.compute_dtype
        ).contiguous()
        for offset, index in enumerate(unique_indices):
            self._rows[index] = normalized_rows[offset]


@dataclass(frozen=True)
class SelectionProposal:
    """The best currently available channel before its covariance row is fetched."""

    channel_idx: int
    gain: float
    conditional_variance: float
    residual_norm_sq: float


@dataclass(frozen=True)
class FullSpaceSelectionResult:
    """Ordered result of one matrix's full-space forward selection."""

    matrix_key: MatrixKey
    indices: torch.Tensor
    gains: torch.Tensor
    coverage: torch.Tensor
    conditional_variances: torch.Tensor
    ridge: float
    ridge_scale: float
    target_energy: float
    num_tokens: int
    row_diagonal_abs_errors: torch.Tensor
    diagnostics: Mapping[str, Union[float, int, bool]]


class NumericalStabilityError(RuntimeError):
    """Raised when a supposedly positive ridge Cholesky pivot is invalid."""


class FullSpaceForwardSelector:
    """One matrix's exact full-space ridge forward-selection state.

    The selector considers every unselected input channel at every step.  It
    stores only ``G[S, :]``, not the full Gram matrix.  ``covariance_rows``
    receives selected channel indices and returns matching normalized rows.
    """

    def __init__(
        self,
        matrix_statistics: MatrixCalibrationStatistics,
        layer_statistics: LayerCalibrationStatistics,
        covariance_rows: CovarianceRows,
        *,
        ridge_relative: float = 1e-4,
        solve_dtype: torch.dtype = torch.float64,
        min_conditional_variance: float = _DEFAULT_EPS,
        min_conditional_variance_relative: float = 0.0,
        min_cholesky_pivot: float = _DEFAULT_EPS,
        coverage_tolerance: float = 1e-10,
    ) -> None:
        if matrix_statistics.input_dim != layer_statistics.input_dim:
            raise ValueError(
                f"Input dimension mismatch for {matrix_statistics.matrix_key}: "
                f"B has {matrix_statistics.input_dim}, g has {layer_statistics.input_dim}."
            )
        if matrix_statistics.b.shape != (
            matrix_statistics.rank,
            matrix_statistics.input_dim,
        ):
            raise ValueError(
                f"Invalid B shape for {matrix_statistics.matrix_key}: "
                f"{tuple(matrix_statistics.b.shape)}."
            )
        if ridge_relative < 0:
            raise ValueError("ridge_relative must be non-negative.")
        if (min_conditional_variance < 0 or min_conditional_variance_relative < 0
                or min_cholesky_pivot < 0):
            raise ValueError("Numerical thresholds must be non-negative.")
        if not isinstance(solve_dtype, torch.dtype):
            raise TypeError("solve_dtype must be a torch.dtype.")

        self.matrix_statistics = matrix_statistics
        self.layer_statistics = layer_statistics
        self.covariance_rows = covariance_rows
        self.solve_dtype = solve_dtype
        self.min_conditional_variance = float(min_conditional_variance)
        self.min_cholesky_pivot = float(min_cholesky_pivot)
        self.min_conditional_variance_relative = float(min_conditional_variance_relative)
        self.coverage_tolerance = float(coverage_tolerance)
        self.b = matrix_statistics.b.detach().to(device="cpu", dtype=solve_dtype)
        self.g = layer_statistics.g.detach().to(device="cpu", dtype=solve_dtype)
        self.input_dim = int(self.g.numel())
        self.rank = int(matrix_statistics.rank)

        self.ridge_scale = float(self.g.mean().item()) if self.input_dim else 0.0
        self.ridge = float(ridge_relative) * self.ridge_scale

        self.conditional_variance_floor = max(
            self.min_conditional_variance, self.min_conditional_variance_relative * self.ridge_scale)
        self._selected: List[int] = []
        self._g_rows = torch.empty((0, self.input_dim), dtype=solve_dtype)
        self._cholesky = torch.empty((0, 0), dtype=solve_dtype)
        self._gains: List[float] = []
        self._coverage: List[float] = []
        self._conditional_variances: List[float] = []
        self._row_diagonal_abs_errors: List[float] = []
        self._coverage_violation = False

    @property
    def matrix_key(self) -> MatrixKey:
        return self.matrix_statistics.matrix_key

    @property
    def selected_count(self) -> int:
        return len(self._selected)

    @property
    def selected_indices(self) -> Tuple[int, ...]:
        return tuple(self._selected)

    def propose_next(self) -> Optional[SelectionProposal]:
        """Score every remaining channel and return the deterministic argmax."""
        if self.rank == 0 or self.matrix_statistics.target_energy <= 0.0:
            return None

        if not self._selected:
            residual = self.b
            conditional_variance = self.g + self.ridge
        else:
            # P = (G_SS + lambda I)^-1 G_S,:.  cholesky_solve avoids an
            # explicit inverse and the factor is updated incrementally.
            p = torch.cholesky_solve(self._g_rows, self._cholesky)
            b_selected = self.b[:, self._selected]
            residual = self.b - b_selected.matmul(p)
            conditional_variance = (
                self.g + self.ridge - (self._g_rows * p).sum(dim=0)
            )

        residual_norm_sq = residual.square().sum(dim=0)
        valid = torch.isfinite(residual_norm_sq) & torch.isfinite(conditional_variance)
        valid &= conditional_variance > self.conditional_variance_floor
        if self._selected:
            valid[torch.tensor(self._selected, dtype=torch.long)] = False

        gains = torch.full((self.input_dim,), -torch.inf, dtype=self.solve_dtype)
        gains[valid] = residual_norm_sq[valid] / (2.0 * conditional_variance[valid])
        best_gain = torch.max(gains)
        if not torch.isfinite(best_gain):
            return None

        # torch.argmax is first-index for ties, but spell it out to make the
        # tie-breaking contract clear across all distributed ranks.
        tied = torch.nonzero(gains == best_gain, as_tuple=False).flatten()
        channel_idx = int(tied[0].item())
        return SelectionProposal(
            channel_idx=channel_idx,
            gain=float(best_gain.item()),
            conditional_variance=float(conditional_variance[channel_idx].item()),
            residual_norm_sq=float(residual_norm_sq[channel_idx].item()),
        )

    def commit(self, proposal: SelectionProposal, covariance_row: torch.Tensor) -> None:
        """Append a selected channel after obtaining its global covariance row."""
        index = int(proposal.channel_idx)
        if index in self._selected:
            raise ValueError(f"{self.matrix_key}: attempted to select channel {index} twice.")
        if index < 0 or index >= self.input_dim:
            raise IndexError(f"{self.matrix_key}: invalid selected channel {index}.")
        if covariance_row.ndim != 1 or covariance_row.numel() != self.input_dim:
            raise ValueError(
                f"{self.matrix_key}: covariance row has shape {tuple(covariance_row.shape)}, "
                f"expected ({self.input_dim},)."
            )

        row = covariance_row.detach().to(device="cpu", dtype=self.solve_dtype).contiguous()
        diagonal_error = abs(float(row[index].item()) - float(self.g[index].item()))

        old_size = self.selected_count
        alpha = self.g[index] + self.ridge
        if old_size == 0:
            pivot_sq = alpha
            v = torch.empty((0,), dtype=self.solve_dtype)
        else:
            # Rows may differ in their transposed entry by a tiny floating
            # point reduction error.  Symmetrize only G_SS for Cholesky while
            # retaining G_S,: itself for the full-space conditional formula.
            h = 0.5 * (
                self._g_rows[:, index]
                + row[torch.tensor(self._selected, dtype=torch.long)]
            )
            v = _triangular_solve(self._cholesky, h.unsqueeze(1)).squeeze(1)
            pivot_sq = alpha - v.dot(v)

        pivot_value = float(pivot_sq.item())
        if not math.isfinite(pivot_value) or pivot_value <= self.min_cholesky_pivot:
            raise NumericalStabilityError(
                f"{self.matrix_key}: invalid Cholesky pivot while adding channel "
                f"{index}: pivot^2={pivot_value:.6e}, selected={self._selected}, "
                f"ridge={self.ridge:.6e}."
            )

        new_factor = torch.zeros(
            (old_size + 1, old_size + 1), dtype=self.solve_dtype
        )
        if old_size:
            new_factor[:old_size, :old_size] = self._cholesky
            new_factor[old_size, :old_size] = v
        new_factor[old_size, old_size] = torch.sqrt(pivot_sq)
        self._cholesky = new_factor
        self._g_rows = torch.cat((self._g_rows, row.unsqueeze(0)), dim=0)
        self._selected.append(index)
        self._gains.append(float(proposal.gain))
        self._conditional_variances.append(float(proposal.conditional_variance))
        self._row_diagonal_abs_errors.append(diagonal_error)

        coverage = self._current_coverage()
        if self._coverage and coverage + self.coverage_tolerance < self._coverage[-1]:
            self._coverage_violation = True
            raise NumericalStabilityError(
                f"{self.matrix_key}: ridge coverage decreased from "
                f"{self._coverage[-1]:.12g} to {coverage:.12g} after selecting "
                f"channel {index}."
            )
        self._coverage.append(coverage)

    def select_next(self) -> Optional[SelectionProposal]:
        """Select one channel using this selector's covariance-row callback."""
        proposal = self.propose_next()
        if proposal is None:
            return None
        row = self.covariance_rows([proposal.channel_idx])[0]
        self.commit(proposal, row)
        return proposal

    def select(self, count: int, *, strict: bool = True) -> FullSpaceSelectionResult:
        """Select ``count`` channels sequentially in the complete input space."""
        if count < 0:
            raise ValueError("Selection count must be non-negative.")
        target_count = self.selected_count + int(count)
        while self.selected_count < target_count:
            proposal = self.select_next()
            if proposal is None:
                if strict:
                    raise RuntimeError(
                        f"{self.matrix_key}: only selected {self.selected_count} of "
                        f"requested {target_count} channels."
                    )
                break
        return self.result()

    def result(self) -> FullSpaceSelectionResult:
        """Return serializable CPU tensors plus numerical diagnostics."""
        indices = torch.tensor(self._selected, dtype=torch.long)
        gains = torch.tensor(self._gains, dtype=self.solve_dtype)
        coverage = torch.tensor(self._coverage, dtype=self.solve_dtype)
        conditional_variances = torch.tensor(
            self._conditional_variances, dtype=self.solve_dtype
        )
        diagonal_errors = torch.tensor(
            self._row_diagonal_abs_errors, dtype=self.solve_dtype
        )
        diagnostics: Dict[str, Union[float, int, bool]] = {
            "rank": self.rank,
            "selected_count": self.selected_count,
            "input_dim": self.input_dim,
            "ridge_relative_scale": self.ridge_scale,
            "ridge": self.ridge,
            "target_energy": float(self.matrix_statistics.target_energy),
            "coverage_monotonic": not self._coverage_violation,
            "conditional_variance_floor": self.conditional_variance_floor,
            "max_row_diagonal_abs_error": (
                float(diagonal_errors.max().item()) if diagonal_errors.numel() else 0.0
            ),
            "min_selected_conditional_variance": (
                float(conditional_variances.min().item())
                if conditional_variances.numel()
                else 0.0
            ),
        }
        result = FullSpaceSelectionResult(
            matrix_key=self.matrix_key,
            indices=indices,
            gains=gains,
            coverage=coverage,
            conditional_variances=conditional_variances,
            ridge=self.ridge,
            ridge_scale=self.ridge_scale,
            target_energy=float(self.matrix_statistics.target_energy),
            num_tokens=int(self.layer_statistics.num_tokens),
            row_diagonal_abs_errors=diagonal_errors,
            diagnostics=diagnostics,
        )
        validate_fullspace_selection_result(
            result, coverage_tolerance=self.coverage_tolerance
        )
        return result

    def _current_coverage(self) -> float:
        if not self._selected or self.matrix_statistics.target_energy <= 0.0:
            return 0.0
        b_selected = self.b[:, self._selected]
        coefficients = torch.cholesky_solve(b_selected.transpose(0, 1), self._cholesky)
        explained = (b_selected * coefficients.transpose(0, 1)).sum()
        return float((explained / self.matrix_statistics.target_energy).item())


class LayerFullSpaceSelectionGroup:
    """Coordinate Q/K/V selectors to batch shared activation covariance rows."""

    def __init__(
        self,
        selectors: Mapping[MatrixKey, FullSpaceForwardSelector],
        covariance_rows: CovarianceRows,
        proposal_synchronizer: Optional[Callable[
            [Mapping[MatrixKey, Optional[SelectionProposal]]],
            Mapping[MatrixKey, Optional[SelectionProposal]],
        ]] = None,
    ) -> None:
        if not selectors:
            raise ValueError("A layer selection group needs at least one selector.")
        self.selectors = dict(selectors)
        self.covariance_rows = covariance_rows
        self.proposal_synchronizer = proposal_synchronizer

    def select(
        self,
        counts: Mapping[MatrixKey, int],
        *,
        strict: bool = True,
    ) -> Dict[MatrixKey, FullSpaceSelectionResult]:
        """Advance each matrix in rounds, batching new Q/K/V covariance rows."""
        requested = {
            _as_matrix_key(key): int(value)
            for key, value in counts.items()
            if _as_matrix_key(key) in self.selectors
        }
        for key, value in requested.items():
            if value < 0:
                raise ValueError(f"Selection count for {key} must be non-negative.")

        while True:
            local_proposals: Dict[MatrixKey, Optional[SelectionProposal]] = {}
            for matrix_key in sorted(self.selectors, key=_matrix_key_sort_key):
                selector = self.selectors[matrix_key]
                desired = requested.get(matrix_key, 0)
                if selector.selected_count < desired:
                    local_proposals[matrix_key] = selector.propose_next()

            if not local_proposals:
                break

            canonical_proposals = local_proposals
            if self.proposal_synchronizer is not None:
                canonical_proposals = dict(
                    self.proposal_synchronizer(local_proposals))

            proposals: List[Tuple[MatrixKey, SelectionProposal]] = []
            for matrix_key in sorted(canonical_proposals,
                                     key=_matrix_key_sort_key):
                if matrix_key not in self.selectors:
                    raise ValueError(
                        f"Proposal synchronizer returned unknown matrix {matrix_key}.")
                selector = self.selectors[matrix_key]
                desired = requested.get(matrix_key, 0)
                if selector.selected_count >= desired:
                    raise RuntimeError(
                        f"{matrix_key}: received a synchronized proposal after "
                        "its requested selection count was already satisfied.")
                proposal = canonical_proposals[matrix_key]
                if proposal is None:
                    if strict:
                        raise RuntimeError(
                            f"{matrix_key}: only selected {selector.selected_count} of "
                            f"requested {desired} channels."
                        )
                    requested[matrix_key] = selector.selected_count
                    continue
                if not isinstance(proposal, SelectionProposal):
                    raise TypeError(
                        "proposal_synchronizer must return SelectionProposal "
                        "instances or None.")
                proposals.append((matrix_key, proposal))

            if not proposals:
                continue

            requested_rows = [proposal.channel_idx for _, proposal in proposals]
            fetched_rows = self.covariance_rows(requested_rows)
            if fetched_rows.shape[0] != len(proposals):
                raise ValueError(
                    "Covariance-row callback returned a different number of rows than requested."
                )
            for row_offset, (matrix_key, proposal) in enumerate(proposals):
                self.selectors[matrix_key].commit(proposal, fetched_rows[row_offset])

        return {
            matrix_key: selector.result()
            for matrix_key, selector in sorted(self.selectors.items(), key=lambda item: _matrix_key_sort_key(item[0]))
        }


def _selection_count_mapping(
    matrix_keys: Iterable[MatrixKey],
    channels_per_matrix: Union[int, Mapping[MatrixKey, int]],
) -> Dict[MatrixKey, int]:
    keys = [_as_matrix_key(key) for key in matrix_keys]
    if isinstance(channels_per_matrix, int):
        if channels_per_matrix < 0:
            raise ValueError("channels_per_matrix must be non-negative.")
        return {key: int(channels_per_matrix) for key in keys}

    values = {_as_matrix_key(key): int(value) for key, value in channels_per_matrix.items()}
    for key, value in values.items():
        if value < 0:
            raise ValueError(f"Selection count for {key} must be non-negative.")
    return {key: values.get(key, 0) for key in keys}


def select_fullspace_channels(
    calibration: FullSpaceCalibration,
    activation_cache: LayerActivationCache,
    channels_per_matrix: Union[int, Mapping[MatrixKey, int]],
    *,
    ridge_relative: float = 1e-4,
    reduce_sum: Optional[ReduceSum] = None,
    proposal_synchronizer: Optional[Callable[
        [Mapping[MatrixKey, Optional[SelectionProposal]]],
        Mapping[MatrixKey, Optional[SelectionProposal]],
    ]] = None,
    covariance_compute_dtype: torch.dtype = torch.float32,
    covariance_compute_device: Optional[Union[str, torch.device]] = None,
    solve_dtype: torch.dtype = torch.float64,
    min_conditional_variance: float = _DEFAULT_EPS,
    min_cholesky_pivot: float = _DEFAULT_EPS,
    coverage_tolerance: float = 1e-10,
    min_conditional_variance_relative: float = 0.0,
    strict: bool = True,
) -> Dict[MatrixKey, FullSpaceSelectionResult]:
    """Run complete-space ridge forward selection for every target matrix.

    This is the high-level synchronous distributed API.  When ``reduce_sum``
    is collective, every rank must call it with the same calibration and this
    function in the same order.  The group selector sorts layers/matrix keys
    and uses smallest-index tie breaking, making the covariance-row collectives
    deterministic.

    Args:
        calibration: Output of :meth:`FullSpaceCalibrationCollector.finalize`.
        activation_cache: Local cache filled by that collector on this rank.
        channels_per_matrix: A fixed integer K or a mapping keyed by
            ``(module_name, layer_index)``.
        ridge_relative: ``lambda = ridge_relative * mean(g)`` per layer.
        reduce_sum: Optional global-sum callback used for on-demand rows.
        strict: Raise if a requested K cannot be selected rather than returning
            a shorter result.
    """
    counts = _selection_count_mapping(calibration.matrices.keys(), channels_per_matrix)
    results: Dict[MatrixKey, FullSpaceSelectionResult] = {}

    matrices_by_layer: Dict[int, List[MatrixKey]] = defaultdict(list)
    for matrix_key in calibration.matrices:
        matrices_by_layer[matrix_key[1]].append(matrix_key)

    for layer_index in sorted(matrices_by_layer):
        layer_stats = calibration.layer(layer_index)
        row_provider = CachedCovarianceRows(
            activation_cache,
            layer_stats,
            reduce_sum=reduce_sum,
            compute_dtype=covariance_compute_dtype,
            compute_device=covariance_compute_device,
        )
        selectors: Dict[MatrixKey, FullSpaceForwardSelector] = {}
        for matrix_key in sorted(matrices_by_layer[layer_index], key=_matrix_key_sort_key):
            selectors[matrix_key] = FullSpaceForwardSelector(
                calibration.matrix(matrix_key),
                layer_stats,
                row_provider.rows,
                ridge_relative=ridge_relative,
                solve_dtype=solve_dtype,
                min_conditional_variance=min_conditional_variance,
                min_cholesky_pivot=min_cholesky_pivot,
                coverage_tolerance=coverage_tolerance,
                min_conditional_variance_relative=min_conditional_variance_relative,
            )
        group = LayerFullSpaceSelectionGroup(
            selectors, row_provider.rows, proposal_synchronizer)
        results.update(group.select(counts, strict=strict))

    return results


def validate_fullspace_selection_result(
    result: FullSpaceSelectionResult,
    *,
    coverage_tolerance: float = 1e-10,
) -> None:
    """Raise on duplicate channels, non-finite values, or coverage regression."""
    indices = result.indices.detach().cpu()
    if indices.numel() != torch.unique(indices).numel():
        raise AssertionError(f"{result.matrix_key}: selected duplicate input channels.")
    for name, values in (
        ("gains", result.gains),
        ("coverage", result.coverage),
        ("conditional_variances", result.conditional_variances),
    ):
        if values.numel() and not torch.isfinite(values).all():
            raise AssertionError(f"{result.matrix_key}: {name} contains a non-finite value.")
    if result.conditional_variances.numel() and (
        result.conditional_variances <= 0
    ).any():
        raise AssertionError(
            f"{result.matrix_key}: selected a non-positive conditional variance."
        )
    if result.coverage.numel() > 1:
        deltas = result.coverage[1:] - result.coverage[:-1]
        if (deltas < -float(coverage_tolerance)).any():
            raise AssertionError(f"{result.matrix_key}: coverage is not monotonic.")


def brute_force_ridge_marginal_gains(
    b: torch.Tensor,
    full_covariance: torch.Tensor,
    selected_indices: Sequence[int],
    *,
    ridge: float,
    solve_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Reference all-channel ridge marginal gains for small-matrix tests.

    This routine intentionally takes a full covariance matrix and is intended
    only for brute-force validation of :class:`FullSpaceForwardSelector` on
    small dimensions.  Normal selection never constructs this matrix.
    """
    b = b.detach().to(device="cpu", dtype=solve_dtype)
    covariance = full_covariance.detach().to(device="cpu", dtype=solve_dtype)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError("full_covariance must be square.")
    if b.ndim != 2 or b.shape[1] != covariance.shape[0]:
        raise ValueError("B and full_covariance input dimensions do not match.")

    dimension = covariance.shape[0]
    selected = [int(index) for index in selected_indices]
    if len(set(selected)) != len(selected):
        raise ValueError("selected_indices contains duplicates.")
    if any(index < 0 or index >= dimension for index in selected):
        raise IndexError("selected_indices contains an out-of-range channel.")

    g = covariance.diagonal()
    if not selected:
        denominator = g + float(ridge)
        gains = b.square().sum(dim=0) / (2.0 * denominator)
    else:
        index_tensor = torch.tensor(selected, dtype=torch.long)
        h = covariance.index_select(0, index_tensor).index_select(1, index_tensor)
        h = 0.5 * (h + h.transpose(0, 1))
        h.diagonal().add_(float(ridge))
        factor = torch.linalg.cholesky(h)
        g_s_all = covariance.index_select(0, index_tensor)
        p = torch.cholesky_solve(g_s_all, factor)
        residual = b - b.index_select(1, index_tensor).matmul(p)
        denominator = g + float(ridge) - (g_s_all * p).sum(dim=0)
        gains = residual.square().sum(dim=0) / (2.0 * denominator)
    gains[torch.tensor(selected, dtype=torch.long)] = -torch.inf
    gains[denominator <= _DEFAULT_EPS] = -torch.inf
    return gains


__all__ = [
    "CachedCovarianceRows",
    "CovarianceRows",
    "FullSpaceCalibration",
    "FullSpaceCalibrationCollector",
    "FullSpaceForwardSelector",
    "FullSpaceSelectionResult",
    "LayerActivationCache",
    "LayerCalibrationStatistics",
    "LayerFullSpaceSelectionGroup",
    "MatrixCalibrationStatistics",
    "MatrixKey",
    "NumericalStabilityError",
    "ReduceSum",
    "SelectionProposal",
    "brute_force_ridge_marginal_gains",
    "select_fullspace_channels",
    "validate_fullspace_selection_result",
]
