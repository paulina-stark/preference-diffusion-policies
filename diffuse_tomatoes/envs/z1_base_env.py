"""A module that provides a base MuJoCo environment."""

import os
import sys
from typing import Callable

import glfw
import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np
from gymnasium import spaces
from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer
from scipy.spatial.transform import Rotation

from diffuse_tomatoes.envs import detach_branches

from ..geometry.pose3 import Pose3

np.random.seed(1)


class Z1BaseEnv(gym.Env):
    """A class that provides a base MuJoCo environment."""

    metadata = {
        "render_modes": [
            "human",
            "rgb_array",
        ],
        "render_fps": 60,
    }

    def __init__(self, render_mode: str | None = None, nstep: int = 1, key_callback: Callable | None = None, num_episodes: int | None = None):
        """Construct the MuJoCo environment."""
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(
            os.path.join(os.path.dirname(__file__), "..", "..", "scenes", "scene.xml")
        )
        self.data = mujoco.MjData(self.model)

        self._nstep = nstep
        self._key_callback_function = key_callback if key_callback is not None else lambda *a, **k: None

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
            "branch1_lower_geom",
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

        self._exit_requested = False

        self._num_episodes = num_episodes
        self._episode_id = -1

    def set_nstep(self, nstep: int) -> None:
        """Set the number of simulation substeps.

        Args:
            nstep (int): The number of substeps.
        """
        self._nstep = nstep

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Reset the environment and return the initial observation.

        Args:
            seed: The seed for the RNG.
            options: A dictionary with options.

        Returns:
            A tuple of initial observations and an info dictionary.
        """
        self._episode_id += 1
        print("Starting episode", self._episode_id)
        options = {} if options is None else options
        super().reset(seed=seed, options=options)

        if "initial_qpos" in options:
            self.data.qpos[:] = options["initial_qpos"]
            mujoco.mj_forward(self.model, self.data)  # Ensure consistency after manually setting qpos
        else:
            mujoco.mj_resetData(self.model, self.data)

        obs = self._get_obs()
        info = {}
        if self._exit_requested or (self._num_episodes is not None and self._episode_id >= self._num_episodes):
            print(f"Reached the specified number of episodes ({self._num_episodes}). Exiting now.")
            info["exit"] = True
        return obs, info

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        """Take a step in the environment using the provided action.

        Args:
            action: The control action to use for this simulation step.

        Returns:
            A tuple with the observations dict, a reward value, flags for if the simulation is terminated or truncated, and an info dict.
        """
        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data, nstep=self._nstep)
        detach_branches.detach_on_force(self.model, self.data, self._branch_geoms, self._welds, self._gripper_geom_ids)
        obs = self._get_obs()
        reward = 0.0
        terminated = False
        truncated = False
        info = {}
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
                    self.model,
                    self.data,
                    show_left_ui=True,
                    show_right_ui=False,
                    key_callback=self._key_callback_with_exit_impl,
                )
                self._viewer.cam.distance = 1.0
                self._viewer.cam.azimuth = 40
                self._viewer.cam.elevation = -15
                self._viewer.cam.lookat[:] = np.array([0.0, 0.0, 0.4])
            else:
                self._viewer.sync()
            return None
        return self.mujoco_renderer.render(self.render_mode)

    def close(self):
        """Close the simulation and clean up the environment.

        Calling close on an already closed environment has no effect and won't raise an error.
        """
        self.mujoco_renderer = None
        self.viewer = None

        # Drop references so their destructors run (this will call mjv_freeScene/mjr_freeContext under the hood)
        self._con = None
        self._scn = None

        # Tear down the actual OpenGL context last
        if getattr(self, "_ctx", None) is not None:
            self._ctx.free()   # destroys the hidden GLFW/EGL context and unbinds it
            self._ctx = None

        super().close()

    def reattach_all_welds(self):
        """Reattach all welds in the model."""
        detach_branches.reattach_all(self.data, self._branch_geoms, self._welds)

    def get_current_time(self):
        """Return the current simulation time in seconds."""
        return self.data.time

    @property
    def sim_timestep(self):
        """Return the current simulation model's timestep."""
        return self.model.opt.timestep

    def _get_obs(self):
        obs = {
            "state": np.concatenate([self.data.qpos, self.data.qvel]).astype(np.float32, copy=False),
            "state.robot0_joints_pos": self.data.qpos[:7].copy(),
            "state.robot0_joints_vel": self.data.qvel[:7].copy(),
            "camera0_rgb": np.rot90(self._render_cam("wrist_camera_left").copy(), 1),
            "camera1_rgb": np.rot90(self._render_cam("wrist_camera_right").copy(), 1),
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

    def _set_pillar_and_branches_target_poses(
        self,
        z1_base_tform_gripping_pose: Pose3,
        total_number_of_branches_to_use: tuple[int, int] = (2, 6),
        gripping_x_offset_m: float = 0.05,
        gripping_y_offset_m: float = -0.07,
        gripping_z_offset_m: float = -0.045,
        branch_nominal_z_distance_m: float = 0.15,
        branch_position_variation_m: float = 0.05,
        branch_rotation_variation_deg: float = 20.0,
        distance_pillar_center_axis_to_weld_point_m: float = 0.0275,
        probability_of_branch_looking_to_right_of_pillar: float = 0.5,
        branch_free_joint_initial_distance_m: float = 0.12,
    ):
        """Set the pillar and branches target poses for the given gripping pose."""

        def set_z1_base_tform_geom_pose(geom_name: str, z1_base_tform_geom_pose: Pose3):
            geom_id = self.model.body(geom_name).id
            self.model.body_pos[geom_id] = z1_base_tform_geom_pose.pos.to_array()
            self.model.body_quat[geom_id] = z1_base_tform_geom_pose.rot.to_array(scalar_last=False)

        def set_z1_base_tform_free_joint_pose(free_joint_name: str, z1_base_tform_free_joint_pose: Pose3):
            joint_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(self.model.njnt)]
            joint_id = joint_names.index(free_joint_name)
            joint_qpos_adr = self.model.jnt_qposadr[joint_id]
            self.data.qpos[joint_qpos_adr : joint_qpos_adr + 3] = z1_base_tform_free_joint_pose.pos.to_array()
            self.data.qpos[joint_qpos_adr + 3 : joint_qpos_adr + 7] = z1_base_tform_free_joint_pose.rot.to_array(
                scalar_last=False
            )

        # Calculate the z1_base tform to-be-gripped branch weld point transform.
        z1_base_tform_target_weld_point = z1_base_tform_gripping_pose * Pose3(
            x=gripping_x_offset_m, y=gripping_z_offset_m, z=gripping_y_offset_m
        )

        # Calculate the z1_base tform pillar transform.
        weld_point_tform_pillar_center = Pose3(y=+distance_pillar_center_axis_to_weld_point_m)
        z1_base_tform_pillar = Pose3(pos=(z1_base_tform_target_weld_point).pos) * weld_point_tform_pillar_center

        # Calculate the z1_base tform unused branches' weld point transforms (all but the first one).
        number_of_branches_to_use = np.random.randint(
            low=total_number_of_branches_to_use[0], high=total_number_of_branches_to_use[1]
        )
        all_unused_branches = np.array(list(range(len(self._weld_point_geom_names) - 1)))
        np.random.shuffle(all_unused_branches)
        branch_ids_to_move_far_away = all_unused_branches[
            : len(self._weld_point_geom_names) - 1 - (number_of_branches_to_use - 1)
        ]
        z1_base_tform_unused_weld_points = []
        for i in range(len(self._weld_point_geom_names) - 1):
            x = z1_base_tform_pillar.x
            y = (
                z1_base_tform_pillar.y + distance_pillar_center_axis_to_weld_point_m
                if np.random.rand(1) > probability_of_branch_looking_to_right_of_pillar
                else z1_base_tform_pillar.y - distance_pillar_center_axis_to_weld_point_m
            )
            z = (
                z1_base_tform_target_weld_point.z
                - ((i % 2) - 0.5) * 2 * (i // 2 + 1) * branch_nominal_z_distance_m
                + (np.random.rand(1) - 0.5) * 2 * branch_position_variation_m
            )
            rx = 90 + (np.random.rand(1) - 0.5) * 2 * branch_rotation_variation_deg
            ry = (np.random.rand(1) - 0.5) * 2 * branch_rotation_variation_deg
            rz = (np.random.rand(1) - 0.5) * 2 * branch_rotation_variation_deg
            if i in branch_ids_to_move_far_away:
                y = -10.0
            z1_base_tform_unused_weld_points.append(
                Pose3(x=float(x), y=float(y), z=float(z), rx=float(rx), ry=float(ry), rz=float(rz), degrees=True)
            )

        # Color the target branch (which is always the first one) in red and green and all others in green.
        for geom_name in self._branch_geom_names:
            geom_id = self.model.geom(geom_name).id
            if geom_name.startswith("branch1_geom"):
                self.model.geom_rgba[geom_id, :] = [1, 0.2, 0.1, 1]  # red
            else:
                self.model.geom_rgba[geom_id, :] = [0.2, 0.9, 0.1, 1]  # all other branches green

        # Set the length proportions of branch1's upper (red) and lower (green) parts.
        self._set_branch1_proportions(red_proportion=self._sample_red_proportion())

        set_z1_base_tform_geom_pose(self._pillar_geom_name, z1_base_tform_pillar)
        set_z1_base_tform_geom_pose(self._weld_point_geom_names[0], z1_base_tform_target_weld_point)
        set_z1_base_tform_free_joint_pose(
            self._branch_joint_names[0],
            z1_base_tform_target_weld_point * Pose3(z=branch_free_joint_initial_distance_m, rx=90, degrees=True),
        )
        for weld_point_geom_name, z1_base_tform_unused_weld_point in zip(
            self._weld_point_geom_names[1:], z1_base_tform_unused_weld_points
        ):
            set_z1_base_tform_geom_pose(weld_point_geom_name, z1_base_tform_unused_weld_point)

        for branch_joint_name, z1_base_tform_branch_joint in zip(
            self._branch_joint_names[1:], z1_base_tform_unused_weld_points
        ):
            distance = branch_free_joint_initial_distance_m
            if z1_base_tform_branch_joint.y > z1_base_tform_pillar.y:
                distance *= -1
            set_z1_base_tform_free_joint_pose(
                branch_joint_name,
                z1_base_tform_branch_joint * Pose3(z=distance, rx=90, degrees=True),
            )

        self.reattach_all_welds()

    def _set_branch1_proportions(self, red_proportion: float):
        """Set the length proportions of branch1's upper (red) and lower (green) parts."""
        red_proportion = np.clip(red_proportion, 0.0, 1.0)
        upper_length = 0.08 * red_proportion  # total branch length is 0.08m
        upper_geom_id = self.model.geom("branch1_geom").id
        lower_geom_id = self.model.geom("branch1_lower_geom").id

        # Update upper
        self.model.geom_size[upper_geom_id, 1] = upper_length
        self.model.geom_pos[upper_geom_id, 1] = upper_length

        # Update lower
        self.model.geom_size[lower_geom_id, 1] = 0.08 - upper_length
        self.model.geom_pos[lower_geom_id, 1] = upper_length * 2 + (0.08 - upper_length)

    def _sample_red_proportion(self) -> float:
        """Sample a random red proportion for branch1 between 0.0 and 1.0, with a bias towards 1.0 (completely red)."""
        if np.random.rand() < 0.15:  # 15% chance of being exactly 1.0
            return 1.0
        return float(np.random.beta(4, 1))

    def _run_simulation_for_some_time(self):
        """Run the simulation for some time, such that e.g. the welds can move to their attachment points and e.g. the arm can move to the starting pose of the new episode."""
        mujoco.mj_step(self.model, self.data, nstep=800)
        self.data.time = 0.0

    def _key_callback_with_exit_impl(self, keycode: int) -> None:
        """Call this on key presses.

        Press ESC to exit the program. Also execute the key callback function passed to the constructor.
        """
        if keycode == glfw.KEY_ESCAPE:
            self._exit_requested = True
            print("Exiting viewer.")
        self._key_callback_function(keycode)
