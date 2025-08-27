"""A module that provides a base MuJoCo environment."""

import os

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np
from gymnasium import spaces
from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer

from diffuse_tomatoes.envs import detach_branches


class Z1BaseEnv(gym.Env):
    """A class that provides a base MuJoCo environment."""

    metadata = {
        "render_modes": [
            "human",
            "rgb_array",
        ],
        "render_fps": 60,
    }

    def __init__(self, render_mode: str | None = None, nstep: int = 1):
        """Construct the MuJoCo environment."""
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(
            os.path.join(os.path.dirname(__file__), "..", "..", "scenes", "scene.xml")
        )
        self.data = mujoco.MjData(self.model)

        self._nstep = nstep

        self._pillar_geom_name = "pillar"
        self._gripper_joint_name = "jointGripper"
        self._box_bottom_plate_geom_name = "box_bottom_plate"
        self._weld_point_geom_names = [
            "branch1_weld_point",
            "branch2_weld_point",
            "branch3_weld_point",
            "branch4_weld_point",
            "branch5_weld_point",
            "branch6_weld_point",
        ]
        self._branch_geom_names = [
            "branch1_geom",
            "branch2_geom",
            "branch3_geom",
            "branch4_geom",
            "branch5_geom",
            "branch6_geom",
        ]
        self._branch_joint_names = [
            "joint_of_branch1",
            "joint_of_branch2",
            "joint_of_branch3",
            "joint_of_branch4",
            "joint_of_branch5",
            "joint_of_branch6",
        ]
        self._weld_names = [
            "weld_branch1",
            "weld_branch2",
            "weld_branch3",
            "weld_branch4",
            "weld_branch5",
            "weld_branch6",
        ]
        self._gripper_mover_geom_names = [
            "gripper_mover_box1",
            "gripper_mover_box2",
            "gripper_mover_box3",
        ]
        self._gripper_stator_geom_names = [
            "gripper_stator_box1",
            "gripper_stator_box2",
            "gripper_stator_box3",
        ]

        self._branch_geoms = {
            branch_geom_name.replace("_geom", ""): mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, branch_geom_name
            )
            for branch_geom_name in self._branch_geom_names
        }
        self._welds = {
            weld_name.replace("weld_", ""): mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, weld_name)
            for weld_name in self._weld_names
        }
        self._gripper_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in self._gripper_stator_geom_names + self._gripper_mover_geom_names
        ]

        obs_dim = self.model.nq + self.model.nv
        act_dim = self.model.nu

        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float64)
        self.action_space = spaces.Box(
            low=self.model.actuator_ctrlrange[:, 0],
            high=self.model.actuator_ctrlrange[:, 1],
            shape=(act_dim,),
            dtype=np.float64,
        )

        self.width = 224
        self.height = 224

        self._ctx = mujoco.GLContext(self.width, self.height)
        self._ctx.make_current()

        self._opt = mujoco.MjvOption()
        self._scn = mujoco.MjvScene(self.model, maxgeom=10_000)
        self._con = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)

        self.render_mode = render_mode
        self.viewer = None

        self.mujoco_renderer = MujocoRenderer(
            self.model,
            self.data,
            None,
            448,
            448,
            1000,
            None,
            "overview_cam",
            {},
        )

    def set_nstep(self, nstep: int) -> None:
        """Set the number of simulation substeps.

        Args:
            nstep (int): The number of substeps.
        """
        self._nstep = nstep

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}

        if "initial_qpos" in options:
            self.data.qpos[:] = options["initial_qpos"]
            mujoco.mj_forward(self.model, self.data)  # Ensure consistency after manually setting qpos
        else:
            mujoco.mj_resetData(self.model, self.data)

        obs = self._get_obs()
        info = {}
        return obs, info

    def step(self, action):
        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data, nstep=self._nstep)
        detach_branches.detach_on_force(self.model, self.data, self._branch_geoms, self._welds, self._gripper_geom_ids)
        obs = self._get_obs()
        reward = 0.0
        terminated = False
        truncated = False
        info = {}
        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        obs = {
            "state": np.concatenate([self.data.qpos, self.data.qvel]),
            "joint_pos": self.data.qpos[:7],
            "joint_vel": self.data.qvel[:7],
            "wrist_camera_left": self._render_cam("wrist_camera_left").copy(),
            "wrist_camera_right": self._render_cam("wrist_camera_right").copy(),
        }
        return obs

    def _render_cam(self, cam_name):
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)

        # Update scene from current state
        mujoco.mjv_updateScene(self.model, self.data, self._opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, self._scn)

        # Render to offscreen buffer
        rect = mujoco.MjrRect(0, 0, self.width, self.height)
        mujoco.mjr_render(rect, self._scn, self._con)

        rgb = np.empty((self.height, self.width, 3), dtype=np.uint8)
        depth = np.empty((self.height, self.width), dtype=np.float32)
        mujoco.mjr_readPixels(rgb, depth, rect, self._con)
        return np.flipud(rgb)  # OpenGL origin is bottom-left

    def render(self, mode="human", debug=False):
        if debug:
            if not hasattr(self, "_viewer") or self._viewer is None:
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            else:
                self._viewer.sync()
        else:
            return self.mujoco_renderer.render(self.render_mode)

    def close(self):
        pass

    def reattach_all_welds(self):
        """Reattach all welds in the model."""
        detach_branches.reattach_all(self.data, self._branch_geoms, self._welds)

    def get_current_time(self):
        """Return the current simulation time in seconds."""
        return self.data.time

    @property
    def sim_timestep(self):
        return self.model.opt.timestep
