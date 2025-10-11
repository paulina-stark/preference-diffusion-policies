"""A module that interpolates trajectories."""

from typing import Protocol

import torch


class Interpolator(Protocol):
    """A class for interpolating trajectories."""

    def __init__(self, trajectory: torch.Tensor, action_skip: int) -> None:
        """Initialize interpolator.

        Args:
            trajectory: The trajectory to interpolate.
            action_skip: The number of steps each action gets repeated.
        """
        ...

    def __len__(self):
        """Returns the length of the interpolator.

        Returns:
            The length of the interpolator.
        """
        ...

    def interpolate(self, index: int) -> torch.Tensor:
        """Function that interpolates trajectory at index.

        Args:
            index: The index at which the interpolated trajectory gets returned.

        Returns:
            The interpolated trajectory at index.
        """
        ...


class LinearInterpolator:
    """A class for linearly interpolating trajectories."""

    def __init__(self, trajectory: torch.Tensor, action_skip: int) -> None:
        """Initialize linear interpolator.

        Args:
            trajectory: The trajectory to interpolate.
            action_skip: The number of steps each action gets repeated.
        """
        self._trajectory = trajectory
        self._action_skip = action_skip
        self._num_waypoints = trajectory.shape[0]
        self._total_length = self._num_waypoints * action_skip

        self._inverse_action_skip = 1.0 / action_skip

    def __len__(self):
        """Returns the length of the interpolator.

        Returns:
            The length of the interpolator.
        """
        return self._total_length

    def interpolate(self, index: int) -> torch.Tensor:
        """Function that interpolates trajectory at index.

        Args:
            index: The index at which the interpolated trajectory gets returned.

        Returns:
            The interpolated trajectory at index.
        """
        real_index = index // self._action_skip
        intermediate_index = index % self._action_skip

        if real_index >= self._num_waypoints - 1:
            return self._trajectory[-1]

        alpha = intermediate_index * self._inverse_action_skip

        return (1 - alpha) * self._trajectory[real_index] + alpha * self._trajectory[real_index + 1]
