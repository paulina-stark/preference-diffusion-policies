"""Random Policy Module."""

import torch


class RandomPolicy(torch.nn.Module):
    """A simple policy that returns random actions."""

    def __init__(self):
        super().__init__()
        # A 0-length buffer that follows the module across .to(), .cuda(), .cpu()
        self.register_buffer("_device_sentinel", torch.empty(0), persistent=False)

    @property
    def _device(self) -> torch.device:
        # Exposes a torch.device you can pass as device=self._device
        return self._device_sentinel.device

    def forward(self, observations: dict[str, torch.tensor]) -> torch.tensor:
        """Returns the action to take given the current observations.

        Args:
            observations (dict[str, torch.tensor]): A dictionary containing the current observations.

        Returns:
            torch.tensor: The action to take, typically a tensor representing the action space.
        """
        return torch.randn((7,), device=self._device, dtype=torch.float32)

    def reset(self) -> None:
        """Resets the policy state, if applicable."""
        # No state to reset in this random policy
        pass
