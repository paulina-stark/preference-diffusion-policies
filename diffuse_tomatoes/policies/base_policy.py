"""Base policy interface for reinforcement learning agents."""

from typing import Protocol

import torch
import numpy as np


class BasePolicy(Protocol):
    """Base interface for a policy in reinforcement learning."""

    def to(self, device: torch.device) -> "BasePolicy":
        """Moves the policy to the specified device.

        Args:
            device: The device to move the policy to.

        Returns:
            The policy instance on the specified device.
        """
        ...
    
    def forward(self, observations: dict[str, np.ndarray]) -> np.ndarray:
        """Returns the action to take given the current observations.

        Args:
            observations: A dictionary containing the current observations.

        Returns:
            The action to take, typically a numpy array representing the action space.
        """
        ...

    def reset(self) -> None:
        """Resets the policy state, if applicable."""
        ...
