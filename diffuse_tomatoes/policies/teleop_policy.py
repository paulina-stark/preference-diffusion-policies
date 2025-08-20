"""TeleopPolicy class for executing actions based on leader-arm input."""
import torch
import numpy as np
from diffuse_tomatoes.scripts.leader_reader import LeaderArmInterface

class TeleopPolicy(torch.nn.Module):
    """TeleopPolicy that outputs actions based on leader-arm joint angles."""

    def __init__(self, action_space=None):
        super().__init__()
        self.register_buffer("_device_sentinel", torch.empty(0), persistent=False)
        self.action_space = action_space
        self._initial_qpos = None

        # Initialize the leader arm interface.
        self._leader = LeaderArmInterface()

    @property
    def _device(self) -> torch.device:
        return self._device_sentinel.device

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """Returns the action to take given the current observations.

        Args:
            observations: A dictionary containing the current observations.

        Returns:
            torch.tensor: The action to take, typically a tensor representing the action space.
        """

        joint_angles = torch.Tensor(self._leader.get_joint_angles())
        if joint_angles is None:
            raise ValueError("Leader joint angles not available.")

        # Optionally clip to action space if provided
        if self.action_space is not None:
            low = torch.tensor(self.action_space.low, device=self._device, dtype=joint_angles.dtype)
            high = torch.tensor(self.action_space.high, device=self._device, dtype=joint_angles.dtype)
            action = torch.clamp(joint_angles, low, high)
        else:
            action = joint_angles

        return action

    def reset(self, initial_qpos: torch.Tensor = None) -> None:
        """
        Resets the policy state, optionally storing initial joint positions.
        """
        self._initial_qpos = initial_qpos

