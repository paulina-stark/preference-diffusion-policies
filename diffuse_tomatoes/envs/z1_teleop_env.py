"""A module that provides a MuJoCo environment to teleoperate the simulated arm."""

from time import sleep

import glfw
import mujoco
import numpy as np

from diffuse_tomatoes.envs import detach_branches

from .z1_base_env import Z1BaseEnv


class Z1TeleopEnv(Z1BaseEnv):
    """A class that provides a MuJoCo environment to teleoperate the simulated arm."""

    def __init__(self, nstep: int = 1, render_mode: str | None = None):
        """Construct the MuJoCo environment."""
        super().__init__(nstep=nstep, render_mode=render_mode)
        self.recording = False

    def reset(self, seed: int | None = None, options: dict = {}) -> tuple[dict, dict]:
        """Reset the environment and return the initial observation.

        Args:
            seed: The seed for the RNG.
            options: A dictionary with options.

        Returns:
            A tuple of initial observations and an info dictionary.
        """
        while not self.recording:
            sleep(0.1)
        obs, info = super().reset(seed, options)
        self._set_plant_pose_in_front_of_arm()
        return obs, info

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        """Take a step in the environment using the provided action.

        Args:
            action: The control action to use for this simulation step.

        Returns:
            A tuple with the observations dict, a reward value, flags for if the simulation is terminated or truncated, and an info dict.
        """
        obs, reward, terminated, truncated, info = super().step(action)
        terminated = not self.recording
        return obs, reward, terminated, truncated, info

    def render(self, mode: str = "human", debug: bool = False) -> np.ndarray | None:
        """Render a frame of the simulation.

        Args:
            mode: The mode to use.
            debug: If True, launch a passive viewer and sync it, else return the image as numpy array.

        Returns:
            A numpy array in the specified render mode format (usually RGB) or None for the debug mode.
        """
        if debug:
            if not hasattr(self, "_viewer") or self._viewer is None:
                self._viewer = mujoco.viewer.launch_passive(
                    self.model, self.data, show_left_ui=True, show_right_ui=False, key_callback=self._key_callback
                )
            else:
                self._viewer.sync()
            return None
        return self.mujoco_renderer.render(self.render_mode)

    def close(self):
        """Close the simulation and clean up the environment.

        Calling close on an already closed environment has no effect and won't raise an error.
        """
        super().close()

    def _get_obs(self):
        return super()._get_obs()

    def _key_callback(self, keycode):
        # SPACE toggles recording.
        if keycode == glfw.KEY_SPACE:
            self.recording = not self.recording
            print(f"Recording toggled: {self.recording}")

        elif keycode == glfw.KEY_ESCAPE:
            print("Exiting viewer.")
            if hasattr(self, "_viewer") and self._viewer is not None:
                self._viewer.close()
                self._viewer = None

    def _set_plant_pose_in_front_of_arm(self, x_offset=0.5, y_offset=0.0, z_offset=0.1):
        """Set the plant (pillar and branches) to a fixed pose in front of the arm."""
        # Set the pillar position.
        pillar_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pillar")
        self.model.body_pos[pillar_body_id] = np.array([x_offset, y_offset, z_offset])

        # Set the weld points for the branches.
        branch1_weld_point_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "branch1_weld_point")
        branch2_weld_point_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "branch2_weld_point")
        branch3_weld_point_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "branch3_weld_point")

        pos_branch_1 = np.array([x_offset, 0.025, z_offset + 0.15])
        pos_branch_2 = np.array([x_offset, -0.025, z_offset + 0.2])
        pos_branch_3 = np.array([x_offset, 0.025, z_offset + 0.25])

        self.model.body_pos[branch1_weld_point_id] = pos_branch_1
        self.model.body_pos[branch2_weld_point_id] = pos_branch_2
        self.model.body_pos[branch3_weld_point_id] = pos_branch_3

        joint_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(self.model.njnt)]

        # Set the position of branch 1.
        joint_of_branch1_id = joint_names.index("joint_of_branch1")
        branch1_qpos_adr = self.model.jnt_qposadr[joint_of_branch1_id]
        self.data.qpos[branch1_qpos_adr : branch1_qpos_adr + 3] = pos_branch_1 * 10.2
        self.data.qpos[branch1_qpos_adr + 3 : branch1_qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])

        # Set the position of branch 2.
        joint_of_branch2_id = joint_names.index("joint_of_branch2")
        branch2_qpos_adr = self.model.jnt_qposadr[joint_of_branch2_id]
        self.data.qpos[branch2_qpos_adr : branch2_qpos_adr + 3] = pos_branch_2 * 10.2
        self.data.qpos[branch2_qpos_adr + 3 : branch2_qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])

        # Set the position of branch 3.
        joint_of_branch3_id = joint_names.index("joint_of_branch3")
        branch3_qpos_adr = self.model.jnt_qposadr[joint_of_branch3_id]
        self.data.qpos[branch3_qpos_adr : branch3_qpos_adr + 3] = pos_branch_3 * 10.2
        self.data.qpos[branch3_qpos_adr + 3 : branch3_qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])

        # Set the branch joint positions (assuming free joints).
        detach_branches.reattach_all(self.data, self._branch_geoms, self._welds)

        mujoco.mj_step(self.model, self.data, nstep=800)
