"""A module that provides a MuJoCo environment to teleoperate the simulated arm."""

from time import sleep

import glfw
import numpy as np

from ..geometry.pose3 import Pose3
from .z1_base_env import Z1BaseEnv


class Z1TeleopEnv(Z1BaseEnv):
    """A class that provides a MuJoCo environment to teleoperate the simulated arm."""

    def __init__(
        self,
        nstep: int = 1,
        render_mode: str | None = None,
        num_episodes: int | None = None,
        randomize_visuals: bool = False,
        auto_record: bool = False,
    ):
        """Construct the MuJoCo environment.

        Args:
            nstep: Number of simulation steps per control step.
            render_mode: Rendering mode.
            num_episodes: Number of episodes to run.
            randomize_visuals: Whether to randomize visual properties.
            auto_record: If True, start recording automatically (for automated policy rollouts).
        """
        super().__init__(
            nstep=nstep,
            render_mode=render_mode,
            key_callback=self._key_callback,
            num_episodes=num_episodes,
            randomize_visuals=randomize_visuals,
        )
        self._recording = auto_record
        self._reset_request_reported = False

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Reset the environment and return the initial observation.

        Args:
            seed: The seed for the RNG.
            options: A dictionary with options.

        Returns:
            A tuple of initial observations and an info dictionary.
        """
        obs, info = super().reset(seed=seed, options=options)
        # Use self.np_random for proper seeding (set by super().reset())
        x = float(self.np_random.uniform(low=0.35, high=0.50))
        y = float(self.np_random.uniform(low=-0.15, high=0.15))
        z = float(self.np_random.uniform(low=0.25, high=0.45))
        rx = float(self.np_random.uniform(low=-20, high=20))
        ry = float(self.np_random.uniform(low=-20, high=20))
        rz = float(self.np_random.uniform(low=-20, high=20))
        self._set_pillar_and_branches_target_poses(Pose3(x=x, y=y, z=z, rx=90.0 + rx, ry=ry, rz=rz, degrees=True))
        obs = self._get_obs()
        return obs, info

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        """Take a step in the environment using the provided action.

        Args:
            action: The control action to use for this simulation step.

        Returns:
            A tuple with the observations dict, a reward value, flags for if the simulation is terminated or truncated, and an info dict.
        """
        obs, reward, terminated, truncated, info = super().step(action)
        if not self._reset_request_reported:
            # Don't terminate based on recording state for automated rollouts
            # terminated = not self._recording
            self._reset_request_reported = True
        return obs, reward, terminated, truncated, info

    def render(self, mode: str = "human", debug: bool = False) -> np.ndarray | None:
        """Render a frame of the simulation.

        Args:
            mode: The mode to use.
            debug: If True, launch a passive viewer and sync it, else return the image as numpy array.

        Returns:
            A numpy array in the specified render mode format (usually RGB) or None for the debug mode.
        """
        return super().render(mode, debug)

    def close(self):
        """Close the simulation and clean up the environment.

        Calling close on an already closed environment has no effect and won't raise an error.
        """
        super().close()

    def _get_obs(self):
        return super()._get_obs()

    def _key_callback(self, keycode: int) -> None:
        # SPACE toggles recording.
        if keycode == glfw.KEY_SPACE:
            self._recording = not self._recording
            self._reset_request_reported = False
            print(f"Recording toggled, new value is: {self._recording}")
