"""ReplayPolicy class for executing actions based on pre-recorded trajectories from a zarr datastore."""

import numcodecs
import numpy as np
import torch
from diffusion_policy.common.replay_buffer import ReplayBuffer
from imagecodecs.numcodecs import Jpegxl

numcodecs.register_codec(Jpegxl)


class ReplayPolicy(torch.nn.Module):
    """A policy that replays actions from pre-recorded trajectories stored in a zarr datastore."""

    def __init__(self):
        """Initialize the ReplayPolicy with a path to a zarr file.

        Args:
            zarr_file_path: The path to the zarr datastore file containing the recorded trajectories.
            normalize_timestamps: If True, normalizes timestamps to start from zero.
            timestamp_speedup_factor: Factor by which to speed up the timestamps.
        """
        super().__init__()

    def forward(self, observations: dict[str, np.ndarray]) -> np.ndarray:
        """Returns the action to take given the current observations.

        Args:
            observations: A dictionary containing the current observations.

        Returns:
            The action to take, typically a numpy array representing the action space.
        """
        action = observations["next_action"]

        return action.astype(np.float32)

    def reset(self) -> None:
        """Resets the policy state, if applicable."""
        pass
