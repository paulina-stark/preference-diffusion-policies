"""Random Policy Module."""

import numpy as np
import torch


class RandomPolicy(torch.nn.Module):
    """A simple policy that returns random actions."""

    def __init__(self):
        """Initialize the RandomPolicy."""
        super().__init__()

    def forward(self, observations: dict[str, np.ndarray]) -> np.ndarray:
        """Returns the action to take given the current observations.

        Args:
            observations: A dictionary containing the current observations.

        Returns:
            The action to take, typically a numpy array representing the action space.
        """
        del observations
        return np.random.randn((7,), dtype=np.float32)

    def reset(self) -> None:
        """Resets the policy state, if applicable."""
        # No state to reset in this random policy
        pass
