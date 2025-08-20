"""A module that provides a MuJoCo environment to teleoperate the simulated arm."""

import os

from .base_env import BaseEnv


class Z1TeleopEnv(BaseEnv):
    """A class that provides a MuJoCo environment to teleoperate the simulated arm."""

    def __init__(self):
        """Construct the MuJoCo environment."""
        super().__init__(os.path.join(os.path.dirname(__file__), "..", "..", "scenes", "scene.xml"))

    def reset(self, seed=None, options=None):
        return super().reset(seed, options)

    def step(self, action, nstep=1):
        return super().step(action, nstep)

    def render(self, mode="human", debug=False):
        super().render(mode, debug)

    def close(self):
        pass

    def _get_obs(self):
        return super()._get_obs()
