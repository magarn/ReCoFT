"""Offline exact/randomized SVD targets compatible with the existing selector.

This module does not load a model, run calibration, change CPU thread counts,
or alter the caller's random-number-generator state.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import time
from typing import Mapping

import torch


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@contextmanager
def _isolated_seed(seed: int, device: torch.device):
    """Seed only the generators used here, restoring their previous states."""
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [device.index]
    with torch.random.fork_rng(devices=cuda_devices):
        # torch.manual_seed also seeds other CUDA devices; avoid that side effect.
        torch.random.default_generator.manual_seed(seed)
        if cuda_devices:
            torch.cuda.default_generators[device.index].manual_seed(seed)
        yield


def _choose_rank(singular_values, total_energy, *, max_rank, eta):
    if singular_values.numel() == 0 or total_energy <= 0.0:
        return 0
    cumulative_ratio = torch.cumsum(singular_values.square(), dim=0) / total_energy
    rank = int(torch.searchsorted(cumulative_ratio, float(eta)).item()) + 1
    return min(rank, int(max_rank), int(singular_values.numel()))


def _positive_integer(value, name, *, allow_zero=False):
    if isinstance(value, bool) or int(value) != value:
        raise ValueError(f"{name} must be an integer.")
    lower_bound = 0 if allow_zero else 1
    if int(value) < lower_bound:
        raise ValueError(f"{name} must be >= {lower_bound}.")
    return int(value)


def _sort_key(key):
    # Match the existing (projection_name, layer_index) metadata ordering.
    if isinstance(key, tuple) and len(key) == 2:
        return (0, int(key[1]), str(key[0]))
    return (1, 0, str(key))


@torch.no_grad()
def compute_svd_targets(
    weight_deltas: Mapping,
    *,
    method="exact",
    max_rank=64,
    eta=0.90,
    oversampling=16,
    power_iterations=1,
    seed=1234,
    device="cpu",
):
    """Return ``(targets, diagnostics)`` without modifying the input tensors.

    Targets use the original ``{rank, shape, s, vh}`` schema. Factors are
    contiguous CPU FP32 tensors; zero-energy matrices contain only rank/shape.
    Non-matrix tensors are skipped, as in the original target construction.

    ``exact`` performs the full economy SVD and chooses rank using its full
    spectrum before applying ``max_rank``, matching the original implementation.
    ``randomized`` uses sketch width ``min(max_rank + oversampling, min(shape))``
    and ``power_iterations`` power iterations. Its energy denominator is the
    complete matrix's Frobenius energy, never just the sampled spectrum.

    Each matrix's ``svd_sec`` includes transfer/conversion, factorization, rank
    choice, and returned-factor CPU copies. Frobenius-energy diagnostics are
    excluded from that number and recorded in ``diagnostics_sec``. The enclosing
    ``overall_stage_sec`` includes both, plus loop/RNG bookkeeping. CUDA work is
    synchronized at timing boundaries. No distributed collectives are used.

    Matrix diagnostics retain the same keys as ``targets``. Per-matrix random
    seeds are ``(seed + sorted_position) % 2**63``; CPU and participating CUDA
    RNG states are restored after every randomized factorization.
    """
    if method not in {"exact", "randomized"}:
        raise ValueError("method must be 'exact' or 'randomized'.")
    max_rank = _positive_integer(max_rank, "max_rank")
    oversampling = _positive_integer(oversampling, "oversampling", allow_zero=True)
    power_iterations = _positive_integer(
        power_iterations, "power_iterations", allow_zero=True
    )
    if not math.isfinite(float(eta)) or not 0.0 < float(eta) <= 1.0:
        raise ValueError("eta must lie in (0, 1].")
    compute_device = torch.device(device)
    if compute_device.type not in {"cpu", "cuda"}:
        raise ValueError("Only CPU and CUDA SVD devices are supported.")
    if compute_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA SVD requested, but CUDA is unavailable.")
        if compute_device.index is None:
            compute_device = torch.device("cuda", torch.cuda.current_device())

    targets = {}
    matrix_diagnostics = {}
    skipped = {}
    total_svd_sec = 0.0
    total_diagnostics_sec = 0.0
    _synchronize(compute_device)
    stage_start = time.perf_counter()

    for position, key in enumerate(sorted(weight_deltas, key=_sort_key)):
        source = weight_deltas[key]
        if not isinstance(source, torch.Tensor):
            raise TypeError(f"{key!r}: expected a torch.Tensor.")
        if source.ndim != 2:
            skipped[key] = {"reason": "not_a_matrix", "shape": tuple(source.shape)}
            continue
        if source.is_complex():
            raise ValueError(f"{key!r}: complex-valued updates are unsupported.")

        # Exclude pre-existing CUDA work before measuring a blocking CPU copy.
        _synchronize(source.device)
        _synchronize(compute_device)
        transfer_start = time.perf_counter()
        matrix = source.detach().to(device=compute_device, dtype=torch.float32)
        _synchronize(compute_device)
        transfer_sec = time.perf_counter() - transfer_start

        diagnostic_start = time.perf_counter()
        if not bool(torch.isfinite(matrix).all().item()):
            raise ValueError(f"{key!r}: update contains non-finite values.")
        # Accumulate in float64 without retaining a complete float64 matrix.
        total_energy = float(matrix.square().sum(dtype=torch.float64).item())
        if not math.isfinite(total_energy):
            raise ValueError(f"{key!r}: FP32 squared update energy is non-finite.")
        _synchronize(compute_device)
        diagnostic_sec = time.perf_counter() - diagnostic_start

        _synchronize(compute_device)
        factor_start = time.perf_counter()
        shape = tuple(matrix.shape)
        sketch_rank = min(max_rank + oversampling, min(shape))
        matrix_seed = (int(seed) + position) % (2**63)
        if total_energy == 0.0 or min(shape) == 0:
            rank = 0
            result = {"rank": 0, "shape": shape}
        else:
            if method == "exact":
                u, singular_values, vh = torch.linalg.svd(matrix, full_matrices=False)
                del u
                rank_energy = float(singular_values.square().sum().item())
            else:
                with _isolated_seed(matrix_seed, compute_device):
                    u, singular_values, v = torch.svd_lowrank(
                        matrix, q=sketch_rank, niter=power_iterations
                    )
                del u
                vh = v.transpose(0, 1)
                rank_energy = total_energy
            rank = _choose_rank(
                singular_values, rank_energy, max_rank=max_rank, eta=eta
            )
            result = {"rank": rank, "shape": shape}
            if rank:
                # Clone even for CPU inputs so returned factors own compact storage.
                result["s"] = singular_values[:rank].to("cpu").contiguous().clone()
                result["vh"] = vh[:rank].to("cpu").contiguous().clone()
            del singular_values, vh
            if method == "randomized":
                del v
        _synchronize(compute_device)
        svd_sec = transfer_sec + time.perf_counter() - factor_start
        targets[key] = result

        diagnostic_start = time.perf_counter()
        retained_energy = (
            float(result["s"].double().square().sum().item()) if rank else 0.0
        )
        captured = retained_energy / total_energy if total_energy > 0.0 else 0.0
        matrix_diagnostics[key] = {
            "shape": shape,
            "rank": rank,
            "sketch_rank": sketch_rank if method == "randomized" else None,
            "seed": matrix_seed if method == "randomized" else None,
            "svd_sec": svd_sec,
            "total_energy": total_energy,
            "retained_energy": retained_energy,
            "captured_energy_fraction": captured,
            "energy_target_met": total_energy == 0.0 or captured + 1e-7 >= float(eta),
        }
        diagnostic_sec += time.perf_counter() - diagnostic_start
        matrix_diagnostics[key]["diagnostics_sec"] = diagnostic_sec
        total_svd_sec += svd_sec
        total_diagnostics_sec += diagnostic_sec
        del matrix

    _synchronize(compute_device)
    overall_stage_sec = time.perf_counter() - stage_start
    diagnostics = {
        "method": method,
        "device": str(compute_device),
        "max_rank": max_rank,
        "eta": float(eta),
        "oversampling": oversampling,
        "power_iterations": power_iterations,
        "seed": int(seed),
        "overall_stage_sec": overall_stage_sec,
        "svd_total_sec": total_svd_sec,
        "diagnostics_sec": total_diagnostics_sec,
        "timing_note": (
            "svd_sec includes transfer, factorization, rank choice, and CPU factor "
            "copies; it excludes energy diagnostics. overall_stage_sec includes "
            "all diagnostics and loop/RNG bookkeeping."
        ),
        "matrices": matrix_diagnostics,
        "skipped": skipped,
    }
    return targets, diagnostics
