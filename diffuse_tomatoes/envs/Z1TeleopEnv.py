"""A module that provides a MuJoCo enviroment."""

import os

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np
from gymnasium import spaces
from scipy.spatial.transform import Rotation

from diffuse_tomatoes.envs import detach_branches



class Z1TeleopEnv(gym.Env):
    """A class that provides a MuJoCo enviroment."""

    def __init__(self):
        """Construct the MuJoCo enviroment."""
        super().__init__()
        model_path = os.path.join(os.path.dirname(__file__), "..", "..", "scenes", "scene.xml")
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)

        self.branch_geoms = {
            "branch1": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "branch1_geom"),
            "branch2": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "branch2_geom"),
            "branch3": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "branch3_geom"),
        }

        self.welds = {
            "branch1": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "weld_branch1"),
            "branch2": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "weld_branch2"),
            "branch3": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "weld_branch3"),
        }

        self.gripper_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in [
                "gripper_stator_box1",
                "gripper_stator_box2",
                "gripper_stator_box3",
                "gripper_mover_box1",
                "gripper_mover_box2",
                "gripper_mover_box3",
            ]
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
        mujoco.mj_step(self.model, self.data)
        detach_branches.detach_on_force(self.model, self.data, self.branch_geoms, self.welds, self.gripper_geom_ids)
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
        detach_branches.reattach_all(self.data, self.branch_geoms, self.welds)

    def get_current_time(self):
        """Return the current simulation time in seconds."""
        return self.data.time

    def calculate_target_poses_for_peduncle(
        self, arm_movement_data: dict[int, tuple[np.ndarray, np.ndarray]], peduncle_geom_name: str, hook_geom_name: str
    ) -> dict[int, np.ndarray | None]:
        """Return the pose the target peduncle should be in such that it is grasped by the gripper.

        Args:
            arm_movement_data: A mapping from episode ids to the Z1 trajectory data recording.
            peduncle_geom_name: The peduncle geom's name in the scene XML file.
            hook_geom_name: The hook thumper geom's name in the scene XML file.

        Returns:
            A mapping from episode id to peduncle geom target pose as a 7-dimensional numpy array ([x, y, z, w, rx, ry, rz]).
        """
        # Get the MuJoCo IDs of the relevant geoms.
        hook_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, hook_geom_name)

        # Calculate where the hook was closed.
        episode_to_goal_states_in_robot_base_frame = self._get_goal_states_in_robot_base_frame(
            arm_movement_data, hook_geom_id
        )

        return episode_to_goal_states_in_robot_base_frame

    def _get_goal_states_in_robot_base_frame(
        self, arm_movement_data: dict[int, tuple[np.ndarray, np.ndarray]], eef_geom_id: int
    ) -> dict[int, np.ndarray | None]:
        """Return goal states in the robot's base frame for each episode in the replay buffer.

        The goal state is defined as the state where the last grasp action in the episode is taken.

        Arguments:
            arm_movement_data: A mapping from episode ids to the Z1 trajectory data recording.
            eef_geom_id: The hook thumper geom's id in the scene XML file.

        Returns:
            A dictionary mapping episode ids to the end-effector poses in the robot base's frame.
            The pose is given as a 7-dimensional numpy array in the format [x, y, z, w, rx, ry, rz].
            If no goal state can be returned for an epoisode, its dict value is set to None.
        """
        kOpenThreshold: float = 1.25
        kHysteresis: float = 0.05

        return_dict: dict[int, np.ndarray | None] = {}

        original_qpos = self.data.qpos[:7]

        def forwards_kinematic(joint_angles: np.ndarray, eef_geom_id: int):
            self.data.qpos[:7] = joint_angles
            mujoco.mj_forward(self.model, self.data)
            end_effector_pos = self.data.geom_xpos[eef_geom_id]
            end_effector_mat = self.data.geom_xmat[eef_geom_id].reshape(3, 3)
            end_effector_rot = Rotation.from_matrix(end_effector_mat).as_quat(scalar_first=True)
            return np.hstack([end_effector_pos, end_effector_rot])


        for episode_id, data in arm_movement_data.items():
            joint_angle_data, timestamps = data[0], data[1]
            is_open: bool = False
            for joint_angles in joint_angle_data:
                if not is_open:
                    if joint_angles[-1] < kOpenThreshold:
                        is_open = True
                else:
                    if joint_angles[-1] > kOpenThreshold + kHysteresis:
                        is_open = False
                        if joint_angles[1] > 0.6:
                            robot_base_tform_eef = forwards_kinematic(joint_angles, eef_geom_id)
                            return_dict[episode_id] = robot_base_tform_eef
                            continue

        self.data.qpos[:7] = original_qpos

        return return_dict
