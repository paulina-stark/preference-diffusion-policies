"""Interpolates between two trajectories using linear interpolation."""
import math

import torch


class TrajectoryStitcher:
    """Interpolator class for linear interpolation between two trajectories."""

    def __init__(self, stitching_offset: int):
        """Initialize the Interpolator with two trajectories.

        Args:
            stitching_offset: The offset to apply when stitching the two trajectories together.
        """
        self._stitching_offset = stitching_offset

    def stitch(self, old_trajectory: torch.Tensor, new_trajectory: torch.Tensor, current_idx_in_old_trajectory: int) -> torch.Tensor:
        """Interpolate between the two trajectories between stitching offset using cosine weighting.

        Args:
            old_trajectory: The existing trajectory to stitch with the new one.
            new_trajectory: The trajectory to stitch with the existing one.
            current_idx_in_old_trajectory: The index in the old trajectory to start stitching from.

        Returns:
            The stitched trajectory.
        """
        if len(old_trajectory) - current_idx_in_old_trajectory <= 0:
            return new_trajectory
        if len(old_trajectory) - current_idx_in_old_trajectory < self._stitching_offset:
            actual_stitching_offset = len(old_trajectory) - current_idx_in_old_trajectory
        else:
            actual_stitching_offset = self._stitching_offset

        weighting = 0.5 * (1 + torch.cos(torch.linspace(0, math.pi, self._stitching_offset)))
        weighting = weighting.to(new_trajectory.device, dtype=new_trajectory.dtype)
        stitched_trajectory = torch.zeros_like(new_trajectory, device=new_trajectory.device, dtype=new_trajectory.dtype)
        stitched_trajectory[:actual_stitching_offset] = weighting[-actual_stitching_offset:, None] * old_trajectory[current_idx_in_old_trajectory:current_idx_in_old_trajectory+actual_stitching_offset].clone() + (1 - weighting[:actual_stitching_offset, None]) * new_trajectory[:actual_stitching_offset].clone()
        stitched_trajectory[actual_stitching_offset:] = new_trajectory[actual_stitching_offset:].clone()

        return stitched_trajectory

