"""Full-space greedy updates using the existing selector's working storage.

Only this experimental subclass changes. The original selector and global
allocator remain untouched. ``b`` and ``g`` become the current residual cross
moment and conditional variance, replacing their original FP64 working copies.
Raw calibration statistics, selected Gram rows, and Cholesky storage already
exist in the original implementation; no activation/Gram cache is added.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from recoft.svd_fullspace_selector import (
    FullSpaceForwardSelector,
    NumericalStabilityError,
    SelectionProposal,
)


class IncrementalFullSpaceForwardSelector(FullSpaceForwardSelector):
    """Preserve the original symmetrized block system with rank-one updates."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # .to() aliases already-FP64 inputs. Never overwrite immutable stats.
        if self.b.data_ptr() == self.matrix_statistics.b.data_ptr():
            self.b = self.b.clone()
        if self.g.data_ptr() == self.layer_statistics.g.data_ptr():
            self.g = self.g.clone()
        self.g.add_(self.ridge)
        self._explained_energy = 0.0

    def propose_next(self) -> Optional[SelectionProposal]:
        if self.rank == 0 or self.matrix_statistics.target_energy <= 0.0:
            return None
        residual_norm_sq = self.b.square().sum(dim=0)
        valid = torch.isfinite(residual_norm_sq) & torch.isfinite(self.g)
        valid &= self.g > self.conditional_variance_floor
        if self._selected:
            valid[torch.tensor(self._selected, dtype=torch.long)] = False
        gains = torch.full((self.input_dim,), -torch.inf, dtype=self.solve_dtype)
        gains[valid] = residual_norm_sq[valid] / (2.0 * self.g[valid])
        best_gain = torch.max(gains)
        if not torch.isfinite(best_gain):
            return None
        tied = torch.nonzero(gains == best_gain, as_tuple=False).flatten()
        index = int(tied[0].item())
        return SelectionProposal(
            channel_idx=index,
            gain=float(best_gain.item()),
            conditional_variance=float(self.g[index].item()),
            residual_norm_sq=float(residual_norm_sq[index].item()),
        )

    def commit(self, proposal: SelectionProposal, covariance_row: torch.Tensor) -> None:
        index = int(proposal.channel_idx)
        if index in self._selected:
            raise ValueError(f"{self.matrix_key}: attempted to select channel {index} twice.")
        if not 0 <= index < self.input_dim:
            raise IndexError(f"{self.matrix_key}: invalid selected channel {index}.")
        if covariance_row.ndim != 1 or covariance_row.numel() != self.input_dim:
            raise ValueError(f"{self.matrix_key}: invalid covariance row shape.")

        row = covariance_row.detach().to(device="cpu", dtype=self.solve_dtype).contiguous()
        diagonal = float(self.layer_statistics.g[index].item())
        diagonal_error = abs(float(row[index].item()) - diagonal)
        old_size = self.selected_count
        alpha = diagonal + self.ridge
        raw_b_column = self.matrix_statistics.b[:, index].to(
            device="cpu", dtype=self.solve_dtype
        )
        if old_size:
            indices = torch.tensor(self._selected, dtype=torch.long)
            # Match the original implementation's exact symmetry convention.
            h = 0.5 * (self._g_rows[:, index] + row[indices])
            lower = torch.linalg.solve_triangular(
                self._cholesky, h.unsqueeze(1), upper=False
            )
            weights = torch.linalg.solve_triangular(
                self._cholesky.T, lower, upper=True
            ).squeeze(1)
            pivot = alpha - lower.squeeze(1).dot(lower.squeeze(1))
            innovation_row = row - weights.matmul(self._g_rows)
            raw_b_selected = self.matrix_statistics.b[:, indices].to(
                device="cpu", dtype=self.solve_dtype
            )
            innovation_target = raw_b_column - raw_b_selected.matmul(weights)
        else:
            lower = torch.empty((0, 1), dtype=self.solve_dtype)
            pivot = torch.tensor(alpha, dtype=self.solve_dtype)
            innovation_row = row
            innovation_target = raw_b_column

        pivot_value = float(pivot.item())
        if not math.isfinite(pivot_value) or pivot_value <= self.min_cholesky_pivot:
            raise NumericalStabilityError(
                f"{self.matrix_key}: invalid Cholesky pivot adding {index}: "
                f"pivot^2={pivot_value:.6e}, ridge={self.ridge:.6e}."
            )

        # This uses the actual block pivot/innovation, rather than Q[:,j]/d[j].
        # They differ slightly when FP32 raw rows are not exactly symmetric.
        self.b.addmm_(
            innovation_target.unsqueeze(1), innovation_row.unsqueeze(0),
            alpha=-1.0 / pivot_value,
        )
        self.g.addcmul_(innovation_row, innovation_row, value=-1.0 / pivot_value)
        self._explained_energy += float(innovation_target.square().sum().item()) / pivot_value

        new_factor = torch.zeros((old_size + 1, old_size + 1), dtype=self.solve_dtype)
        if old_size:
            new_factor[:old_size, :old_size] = self._cholesky
            new_factor[old_size, :old_size] = lower.squeeze(1)
        new_factor[old_size, old_size] = torch.sqrt(pivot)
        self._cholesky = new_factor
        self._g_rows = torch.cat((self._g_rows, row.unsqueeze(0)), dim=0)
        self._selected.append(index)
        self._gains.append(float(proposal.gain))
        self._conditional_variances.append(float(proposal.conditional_variance))
        self._row_diagonal_abs_errors.append(diagonal_error)
        coverage = self._current_coverage()
        if self._coverage and coverage + self.coverage_tolerance < self._coverage[-1]:
            self._coverage_violation = True
            raise NumericalStabilityError(f"{self.matrix_key}: incremental coverage decreased.")
        self._coverage.append(coverage)

    def _current_coverage(self) -> float:
        energy = float(self.matrix_statistics.target_energy)
        return self._explained_energy / energy if energy > 0.0 else 0.0

    def direct_coverage(self) -> float:
        """Optional final audit against the original solve, outside timing."""
        if not self._selected or self.matrix_statistics.target_energy <= 0.0:
            return 0.0
        selected = self.matrix_statistics.b[:, self._selected].to(
            device="cpu", dtype=self.solve_dtype
        )
        coefficients = torch.cholesky_solve(selected.T, self._cholesky)
        return float((selected * coefficients.T).sum().item()) / float(
            self.matrix_statistics.target_energy
        )

    def state_storage_bytes(self) -> int:
        """Count the same four working tensors present in the baseline."""
        return sum(t.numel() * t.element_size() for t in (
            self.b, self.g, self._g_rows, self._cholesky
        ))
