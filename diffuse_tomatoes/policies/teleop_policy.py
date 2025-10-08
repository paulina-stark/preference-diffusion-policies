"""TeleopPolicy class for executing actions based on leader-arm input."""

import numpy as np
import torch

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

    def forward(self, observations: dict[str, torch.Tensor]) -> np.ndarray:
        """Returns the action to take given the current observations.

        Args:
            observations: A dictionary containing the current observations.

        Returns:
            The action to take, typically a numpy array representing the action space.
        """
        del observations
        joint_angles = self._leader.get_joint_angles()
        if joint_angles is None:
            raise ValueError("Leader joint angles not available.")

        joint_angles = np.array(joint_angles, dtype=np.float32)

        # Optionally clip to action space if provided
        if self.action_space is not None:
            action = np.clip(joint_angles, self.action_space.low, self.action_space.low)
        else:
            action = joint_angles

        return action

    def reset(self, initial_qpos: np.ndarray | None = None) -> None:
        """Resets the policy state, optionally storing initial joint positions.

        Args:
            initial_qpos: The initial qpos of all joint in the simulated envionment.
        """
        self._initial_qpos = initial_qpos
