"""Base policy interface for reinforcement learning agents."""

from typing import Protocol
import torch

class BasePolicy(Protocol):
    """Base interface for a policy in reinforcement learning."""

    def to(self, device: torch.device) -> "BasePolicy":
        """Moves the policy to the specified device.

        Args:
            device (torch.device): The device to move the policy to.

        Returns:
            BasePolicy: The policy instance on the specified device.
        """
        ...
    
    def forward(self, observations: dict[str, torch.tensor]) -> torch.tensor:
        """Returns the action to take given the current observations.

        Args:
            observations (dict[str, torch.tensor]): A dictionary containing the current observations.

        Returns:
            torch.tensor: The action to take, typically a tensor representing the action space.
        """
        ...

    def reset(self) -> None:
        """Resets the policy state, if applicable."""
        ...
