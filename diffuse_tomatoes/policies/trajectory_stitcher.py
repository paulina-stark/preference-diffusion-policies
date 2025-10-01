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

        self._weighting = 0.5 * (1 + torch.cos(torch.linspace(0, math.pi, stitching_offset)))
        self._device = None
        self._dtype = None

    def _ensure_weighting_on_device(self, device: torch.device, dtype: torch.dtype):
        """Ensure weighting tensor is on the correct device and dtype."""
        if self._device != device or self._dtype != dtype:
            self._weighting = self._weighting.to(device=device, dtype=dtype)
            self._device = device
            self._dtype = dtype

    def stitch(self, old_trajectory: torch.Tensor, new_trajectory: torch.Tensor, current_idx_in_old_trajectory: int) -> torch.Tensor:
        """Interpolate between the two trajectories between stitching offset using cosine weighting.

        Args:
            old_trajectory: The existing trajectory to stitch with the new one.
            new_trajectory: The trajectory to stitch with the existing one.
            current_idx_in_old_trajectory: The index in the old trajectory to start stitching from.

        Returns:
            The stitched trajectory.
        """
        if self._stitching_offset <= 0:
            return new_trajectory

        remaining_length = len(old_trajectory) - current_idx_in_old_trajectory

        if remaining_length <= 0:
            return new_trajectory

        actual_stitching_offset = min(remaining_length, self._stitching_offset)

        self._ensure_weighting_on_device(device=new_trajectory.device, dtype=new_trajectory.dtype)

        if actual_stitching_offset < self._stitching_offset:
            weighting = self._weighting[-actual_stitching_offset:]
        else:
            weighting = self._weighting

        weights = weighting[:, None]

        old_slice = old_trajectory[
            current_idx_in_old_trajectory:current_idx_in_old_trajectory + actual_stitching_offset
        ]
        new_slice = new_trajectory[:actual_stitching_offset]

        stitched_trajectory = new_trajectory.clone()

        stitched_trajectory[:actual_stitching_offset] = (
           weights * old_slice + (1 - weights) * new_slice
        )

        return stitched_trajectory

