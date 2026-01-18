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
from diffuse_tomatoes.envs import kinematic_attachment

from ..geometry.pose3 import Pose3
import time

# Note: Random seed can be set via gymnasium's reset(seed=...) method
# np.random.seed(1)  # Removed fixed seed for proper randomization


class Z1BaseEnv(gym.Env):
    """A class that provides a base MuJoCo environment."""

    metadata = {
        "render_modes": [
            "human",
            "rgb_array",
        ],
        "render_fps": 60,
    }

    def __init__(
        self,
        render_mode: str | None = None,
        nstep: int = 1,
        key_callback: Callable | None = None,
        num_episodes: int | None = None,
        randomize_visuals: bool = True,
    ):
        """Construct the MuJoCo environment.

        Args:
            render_mode: The rendering mode ('human', 'rgb_array', or None).
            nstep: Number of simulation steps per environment step.
            key_callback: Optional callback function for keyboard events.
            num_episodes: Optional limit on number of episodes.
            randomize_visuals: If True, randomize materials and lighting on reset. If False, use default scene.
        """
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(
            os.path.join(os.path.dirname(__file__), "..", "..", "scenes", "scene.xml")
        )
        self.data = mujoco.MjData(self.model)

        self._nstep = nstep
        self._key_callback_function = key_callback if key_callback is not None else lambda *a, **k: None
        self._randomize_visuals = randomize_visuals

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
        self._branch_geom_names_mocap = [
            "branch1_geom_mocap",
            "branch2_geom_mocap",
            "branch3_geom_mocap",
            "branch4_geom_mocap",
            "branch5_geom_mocap",
            "branch6_geom_mocap",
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
        self._gripper_mover_geom_names = [
            "gripper_mover_box1",
            "gripper_mover_box2",
            "gripper_mover_box3",
        ]

        self._branch1_kinematic_attachment = kinematic_attachment.KinematicAttachment(
            self.model, self.data, "branch1", "branch1_weld_site"
        )
        self._branch2_kinematic_attachment = kinematic_attachment.KinematicAttachment(
            self.model, self.data, "branch2", "branch2_weld_site"
        )
        self._branch3_kinematic_attachment = kinematic_attachment.KinematicAttachment(
            self.model, self.data, "branch3", "branch3_weld_site"
        )
        self._branch4_kinematic_attachment = kinematic_attachment.KinematicAttachment(
            self.model, self.data, "branch4", "branch4_weld_site"
        )
        self._branch5_kinematic_attachment = kinematic_attachment.KinematicAttachment(
            self.model, self.data, "branch5", "branch5_weld_site"
        )
        self._branch6_kinematic_attachment = kinematic_attachment.KinematicAttachment(
            self.model, self.data, "branch6", "branch6_weld_site"
        )

        # Mocap geoms (used for collision detection when attached)
        self._branch_geoms_mocap = {
            branch_geom_name.replace("_geom_mocap", ""): mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, branch_geom_name
            )
            for branch_geom_name in self._branch_geom_names_mocap
        }
        # Free geoms (used when detached)
        self._branch_geoms = {
            branch_geom_name.replace("_geom", ""): mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, branch_geom_name
            )
            for branch_geom_name in self._branch_geom_names
        }
        self._gripper_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in self._gripper_mover_geom_names
        ]
        self._near_gripper_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "gripper_mover_box2")]
        # Use mocap geoms for near detection when attached
        self._near_branch_ids = [gid for gid in self._branch_geoms_mocap.values()]

        (self._near_gripper_ids_np, self._near_branch_ids_np, self._near_radii) = (
            detach_branches.precompute_near_culling(self.model, self._near_gripper_ids, self._near_branch_ids)
        )
        self._near_margin = 0.015  # 1.5 cm, adjust if needed
        # Use mocap geoms for detachment detection
        self._branch_geomid_to_deatch_fn = {
            self._branch_geoms_mocap["branch1"]: self._branch1_kinematic_attachment.detach_now,
            self._branch_geoms_mocap["branch2"]: self._branch2_kinematic_attachment.detach_now,
            self._branch_geoms_mocap["branch3"]: self._branch3_kinematic_attachment.detach_now,
            self._branch_geoms_mocap["branch4"]: self._branch4_kinematic_attachment.detach_now,
            self._branch_geoms_mocap["branch5"]: self._branch5_kinematic_attachment.detach_now,
            self._branch_geoms_mocap["branch6"]: self._branch6_kinematic_attachment.detach_now,
        }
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
        self._scn = mujoco.MjvScene(self.model, maxgeom=800)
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

        self._observation_renderer = mujoco.Renderer(self.model, self.width, self.height)

        self._exit_requested = False

        self._num_episodes = num_episodes
        self._episode_id = -1

        # Visualization state for force vectors
        self._viz_force_data = []  # List of (contact_pos, pull_direction_world, force_factor)

    def set_nstep(self, nstep: int) -> None:
        """Set the number of simulation substeps.

        Args:
            nstep (int): The number of substeps.
        """
        self._nstep = nstep

    def _get_attachment_for_geom(self, geom_id: int):
        """Get the kinematic attachment object for a given mocap geom ID."""
        if geom_id == self._branch_geoms_mocap["branch1"]:
            return self._branch1_kinematic_attachment
        elif geom_id == self._branch_geoms_mocap["branch2"]:
            return self._branch2_kinematic_attachment
        elif geom_id == self._branch_geoms_mocap["branch3"]:
            return self._branch3_kinematic_attachment
        elif geom_id == self._branch_geoms_mocap["branch4"]:
            return self._branch4_kinematic_attachment
        elif geom_id == self._branch_geoms_mocap["branch5"]:
            return self._branch5_kinematic_attachment
        elif geom_id == self._branch_geoms_mocap["branch6"]:
            return self._branch6_kinematic_attachment
        return None

    def get_all_attachments(self) -> dict[str, kinematic_attachment.KinematicAttachment]:
        """Get all kinematic attachment objects.

        Returns: A dictionary mapping branch names to their kinematic attachment objects.
        """
        return {
            "branch1": self._branch1_kinematic_attachment,
            "branch2": self._branch2_kinematic_attachment,
            "branch3": self._branch3_kinematic_attachment,
            "branch4": self._branch4_kinematic_attachment,
            "branch5": self._branch5_kinematic_attachment,
            "branch6": self._branch6_kinematic_attachment,
        }

    def _update_visual_elements(self):
        """Randomize materials, checker sizes, lighting for domain randomization.

        This modifies material RGBA values, switches between checker/solid textures,
        randomizes checker sizes via texrepeat, and adjusts lighting parameters.
        """
        # Use a separate RNG for visual randomization so it doesn't depend on the seed
        visual_rng = np.random.RandomState()

        # 70% chance of checker, 30% chance of solid
        use_checker_floor = visual_rng.rand() < 0.7
        use_checker_walls = visual_rng.rand() < 0.7

        # Choose material type (separate materials for floor and walls)
        floor_mat_name = "mat_floor_checker" if use_checker_floor else "mat_floor_solid"
        wall_mat_name = "mat_wall_checker" if use_checker_walls else "mat_wall_solid"

        # Fixed texrepeat for consistent checker size
        floor_texrepeat = np.array([3.0, 3.0])
        wall_texrepeat = np.array([3.0, 3.0])

        # Randomize floor and wall material colors (range 0.3 to 1.0 to avoid too dark)
        floor_color = visual_rng.uniform(0.3, 1.0, size=3)
        wall_color = visual_rng.uniform(0.3, 1.0, size=3)

        # Randomize light properties
        # Hue: Random color with some intensity variation
        light_hue = visual_rng.uniform(0.3, 1.0, size=3)

        # Intensity: Scale the diffuse component (range 0.3 to 0.7)
        light_intensity = visual_rng.uniform(0.3, 0.7)
        light_diffuse = light_hue * light_intensity

        # Position: Randomize within reasonable bounds
        # Original: pos="-0.3 -1 1"
        light_x = visual_rng.uniform(-0.6, 0.0)
        light_y = visual_rng.uniform(-1.5, -0.5)
        light_z = visual_rng.uniform(0.8, 1.2)

        print(f"Floor: {floor_mat_name} (texrepeat={floor_texrepeat}) with color {floor_color}")
        print(f"Walls: {wall_mat_name} (texrepeat={wall_texrepeat}) with color {wall_color}")
        print(
            f"Light: pos=[{light_x:.2f}, {light_y:.2f}, {light_z:.2f}], diffuse={light_diffuse}, intensity={light_intensity:.2f}"
        )

        # Update the geoms to use the selected materials
        try:
            # Get material IDs
            floor_mat_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, floor_mat_name)
            wall_mat_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, wall_mat_name)

            # Update floor geom material and texrepeat
            floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
            if floor_geom_id >= 0 and floor_mat_id >= 0:
                self.model.geom_matid[floor_geom_id] = floor_mat_id
                # Set material color
                self.model.mat_rgba[floor_mat_id, :3] = floor_color
                self.model.mat_rgba[floor_mat_id, 3] = 1.0
                # Set texrepeat for this material
                self.model.mat_texrepeat[floor_mat_id] = floor_texrepeat

            # Update wall geoms material and texrepeat (there are 4 walls)
            wall_geom_names = ["wall_front", "wall_back", "wall_right", "wall_left"]

            for wall_name in wall_geom_names:
                wall_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, wall_name)
                if wall_geom_id >= 0 and wall_mat_id >= 0:
                    self.model.geom_matid[wall_geom_id] = wall_mat_id

            # Set wall material color and texrepeat
            if wall_mat_id >= 0:
                self.model.mat_rgba[wall_mat_id, :3] = wall_color
                self.model.mat_rgba[wall_mat_id, 3] = 1.0
                self.model.mat_texrepeat[wall_mat_id] = wall_texrepeat

            # Update light properties
            light_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_LIGHT, "point_light")
            if light_id >= 0:
                # Update light position
                self.model.light_pos[light_id] = [light_x, light_y, light_z]
                # Update light diffuse color (intensity)
                self.model.light_diffuse[light_id] = light_diffuse

        except Exception as e:
            print(f"Error updating visual elements: {e}")
            import traceback

            traceback.print_exc()

    def get_all_attachments(self) -> dict[str, kinematic_attachment.KinematicAttachment]:
        """Get all kinematic attachment objects.

        Returns: A dictionary mapping branch names to their kinematic attachment objects.
        """
        return {
            "branch1": self._branch1_kinematic_attachment,
            "branch2": self._branch2_kinematic_attachment,
            "branch3": self._branch3_kinematic_attachment,
            "branch4": self._branch4_kinematic_attachment,
            "branch5": self._branch5_kinematic_attachment,
            "branch6": self._branch6_kinematic_attachment,
        }

    def _update_visual_elements(self):
        """Randomize materials, checker sizes, lighting for domain randomization.

        This modifies material RGBA values, switches between checker/solid textures,
        randomizes checker sizes via texrepeat, and adjusts lighting parameters.
        """
        # Use a separate RNG for visual randomization so it doesn't depend on the seed
        visual_rng = np.random.RandomState()

        # 70% chance of checker, 30% chance of solid
        use_checker_floor = visual_rng.rand() < 0.7
        use_checker_walls = visual_rng.rand() < 0.7

        # Choose material type (separate materials for floor and walls)
        floor_mat_name = "mat_floor_checker" if use_checker_floor else "mat_floor_solid"
        wall_mat_name = "mat_wall_checker" if use_checker_walls else "mat_wall_solid"

        # Fixed texrepeat for consistent checker size
        floor_texrepeat = np.array([3.0, 3.0])
        wall_texrepeat = np.array([3.0, 3.0])

        # Randomize floor and wall material colors (range 0.3 to 1.0 to avoid too dark)
        floor_color = visual_rng.uniform(0.3, 1.0, size=3)
        wall_color = visual_rng.uniform(0.3, 1.0, size=3)

        # Randomize light properties
        # Hue: Random color with some intensity variation
        light_hue = visual_rng.uniform(0.3, 1.0, size=3)

        # Intensity: Scale the diffuse component (range 0.3 to 0.7)
        light_intensity = visual_rng.uniform(0.3, 0.7)
        light_diffuse = light_hue * light_intensity

        # Position: Randomize within reasonable bounds
        # Original: pos="-0.3 -1 1"
        light_x = visual_rng.uniform(-0.6, 0.0)
        light_y = visual_rng.uniform(-1.5, -0.5)
        light_z = visual_rng.uniform(0.8, 1.2)

        print(f"Floor: {floor_mat_name} (texrepeat={floor_texrepeat}) with color {floor_color}")
        print(f"Walls: {wall_mat_name} (texrepeat={wall_texrepeat}) with color {wall_color}")
        print(
            f"Light: pos=[{light_x:.2f}, {light_y:.2f}, {light_z:.2f}], diffuse={light_diffuse}, intensity={light_intensity:.2f}"
        )

        # Update the geoms to use the selected materials
        try:
            # Get material IDs
            floor_mat_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, floor_mat_name)
            wall_mat_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, wall_mat_name)

            # Update floor geom material and texrepeat
            floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
            if floor_geom_id >= 0 and floor_mat_id >= 0:
                self.model.geom_matid[floor_geom_id] = floor_mat_id
                # Set material color
                self.model.mat_rgba[floor_mat_id, :3] = floor_color
                self.model.mat_rgba[floor_mat_id, 3] = 1.0
                # Set texrepeat for this material
                self.model.mat_texrepeat[floor_mat_id] = floor_texrepeat

            # Update wall geoms material and texrepeat (there are 4 walls)
            wall_geom_names = ["wall_front", "wall_back", "wall_right", "wall_left"]

            for wall_name in wall_geom_names:
                wall_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, wall_name)
                if wall_geom_id >= 0 and wall_mat_id >= 0:
                    self.model.geom_matid[wall_geom_id] = wall_mat_id

            # Set wall material color and texrepeat
            if wall_mat_id >= 0:
                self.model.mat_rgba[wall_mat_id, :3] = wall_color
                self.model.mat_rgba[wall_mat_id, 3] = 1.0
                self.model.mat_texrepeat[wall_mat_id] = wall_texrepeat

            # Update light properties
            light_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_LIGHT, "point_light")
            if light_id >= 0:
                # Update light position
                self.model.light_pos[light_id] = [light_x, light_y, light_z]
                # Update light diffuse color (intensity)
                self.model.light_diffuse[light_id] = light_diffuse

        except Exception as e:
            print(f"Error updating visual elements: {e}")
            import traceback

            traceback.print_exc()

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Reset the environment and return the initial observation.

        Args:
            seed: The seed for the RNG.
            options: A dictionary with options.

        Returns:
            A tuple of initial observations and an info dictionary.
        """
        self._episode_id += 1
        print(f"Starting episode {self._episode_id+1}/{self._num_episodes}.")
        options = {} if options is None else options
        super().reset(seed=seed, options=options)

        # Update material colors for domain randomization (if enabled)
        if self._randomize_visuals:
            self._update_visual_elements()

        mujoco.mj_resetData(self.model, self.data)

        # Set initial joint positions
        if "initial_qpos" in options:
            # Use provided initial pose
            self.data.qpos[:] = options["initial_qpos"]
        else:
            # Use average starting pose from recordings (calculated from 613 episodes of real-world demonstrations)
            average_start_pose = np.array(
                [0.002557, 0.858116, -0.864121, 0.036445, 0.051037, -0.079962, 0.049898]
            )
            # Apply to robot joint positions (assuming first 7 qpos are robot joints)
            if len(self.data.qpos) >= 7:
                self.data.qpos[:7] = average_start_pose

        mujoco.mj_forward(self.model, self.data)  # Ensure consistency after setting qpos

        # Get observations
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
        # Clear previous visualization data
        self._viz_force_data = []
        for _ in range(self._nstep):
            mujoco.mj_step(self.model, self.data)
            # Check for detachment after physics step
            # Only check detachment for branches that are currently attached
            attached_branch_geoms = {
                gid: detach_fn
                for gid, detach_fn in self._branch_geomid_to_deatch_fn.items()
                if self._get_attachment_for_geom(gid).attached
            }
            if attached_branch_geoms and detach_branches.any_gripper_near_branch(
                self.data,
                self._near_gripper_ids_np,
                self._near_branch_ids_np,
                self._near_radii,
                self._near_margin,
            ):
                viz_data = detach_branches.detach_on_force_fast(
                    self.model, self.data, attached_branch_geoms, self._gripper_geom_ids, force_threshold=100.0
                )
                # Store visualization data from the last substep
                if viz_data:
                    self._viz_force_data = viz_data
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

            # Draw force visualization arrows
            # self._draw_force_arrows()
            return None
        return self.mujoco_renderer.render(self.render_mode)

    def _draw_force_arrows(self):
        """Draw force visualization arrows in the MuJoCo viewer."""
        if not hasattr(self, "_viewer") or self._viewer is None:
            return

        # Reset the user scene geometry count at the start of each frame
        self._viewer.user_scn.ngeom = 0

        # Draw arrows for each contact with force data
        for contact_pos, pull_direction_world, force_factor in self._viz_force_data:
            # Arrow length proportional to force factor, but clamped for visibility
            arrow_length = min(abs(force_factor) * 0.1, 0.2)  # Max 20cm arrow

            # Color based on force factor:
            # Green (force_factor < 0.5): weak force
            # Yellow (0.5 <= force_factor < 1.0): medium force
            # Red (force_factor >= 1.0): strong force (would trigger detachment)
            if force_factor < 0.5:
                color = np.array([0.2, 1.0, 0.2, 1.0])  # Green
            elif force_factor < 1.0:
                # Interpolate from green to yellow
                t = (force_factor - 0.5) / 0.5
                color = np.array([0.2 + 0.8 * t, 1.0, 0.2 * (1 - t), 1.0])  # Green to Yellow
            else:
                # Interpolate from yellow to red
                t = min((force_factor - 1.0) / 2.0, 1.0)  # Saturate at force_factor = 3.0
                color = np.array([1.0, 1.0 * (1 - t), 0.0, 1.0])  # Yellow to Red

            # Draw the arrow using MuJoCo's visualization primitives
            arrow_end = contact_pos + pull_direction_world * arrow_length

            # Add arrow to viewer scene
            if self._viewer.user_scn.ngeom < self._viewer.user_scn.maxgeom:
                geom = self._viewer.user_scn.geoms[self._viewer.user_scn.ngeom]
                self._viewer.user_scn.ngeom += 1

                # Set arrow properties
                geom.type = mujoco.mjtGeom.mjGEOM_ARROW
                geom.size[:] = [0.005, 0.005, arrow_length]  # radius, radius, length
                geom.pos[:] = contact_pos

                # Set rotation matrix to orient arrow along pull direction
                rotation_matrix = self._get_rotation_matrix_for_arrow(pull_direction_world)
                geom.mat[:] = rotation_matrix

                geom.rgba[:] = color

    def _get_rotation_matrix_for_arrow(self, direction: np.ndarray) -> np.ndarray:
        """Get rotation matrix to orient an arrow along a given direction.

        Args:
            direction: 3D direction vector (will be normalized)

        Returns:
            Flattened 3x3 rotation matrix (9 elements)
        """
        # Normalize direction
        direction = direction / (np.linalg.norm(direction) + 1e-10)

        # Default arrow points along +Z in MuJoCo
        default_dir = np.array([0.0, 0.0, 1.0])

        # If direction is already along +Z, return identity
        if np.allclose(direction, default_dir):
            return np.eye(3).flatten()

        # If direction is along -Z, rotate 180 degrees around X
        if np.allclose(direction, -default_dir):
            return np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]).flatten()

        # Compute rotation axis (cross product)
        axis = np.cross(default_dir, direction)
        axis_norm = np.linalg.norm(axis)

        if axis_norm < 1e-10:
            return np.eye(3).flatten()

        axis = axis / axis_norm

        # Compute rotation angle
        angle = np.arccos(np.clip(np.dot(default_dir, direction), -1.0, 1.0))

        # Rodrigues' rotation formula
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])

        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
        return R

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
            self._ctx.free()  # destroys the hidden GLFW/EGL context and unbinds it
            self._ctx = None

        super().close()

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
        self._observation_renderer.update_scene(self.data, camera=cam_name)
        img = self._observation_renderer.render()
        return img

    def _set_pillar_and_branches_target_poses(
        self,
        z1_base_tform_gripping_pose: Pose3,
        total_number_of_branches_to_use: tuple[int, int] = (1, 6),
        gripping_x_offset_m: float = 0.05,
        gripping_y_offset_m: float = -0.07,
        gripping_z_offset_m: float = -0.045,
        branch_nominal_z_distance_m: float = 0.15,
        branch_position_variation_m: float = 0.05,
        branch_rotation_variation_deg: float = 20.0,
        distance_pillar_center_axis_to_weld_point_m: float = 0.0275,
        probability_of_branch_looking_to_right_of_pillar: float = 0.5,
        branch_free_joint_initial_distance_m: float = 0.08,
        target_peduncle_x_noise: float = 0.0,
        target_peduncle_y_noise: float = 0.0,
        target_peduncle_z_noise: float = 0.0,
    ):
        """Set the pillar and branches target poses for the given gripping pose.

        Args:
            target_peduncle_x_noise: Horizontal x noise to apply only to the target peduncle (branch 1).
            target_peduncle_y_noise: Horizontal y noise to apply only to the target peduncle (branch 1).
            target_peduncle_z_noise: Vertical z noise to apply only to the target peduncle (branch 1).
        """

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

        # Save the unnoised z-coordinate for calculating other branches' positions
        unnoised_target_weld_point_z = z1_base_tform_target_weld_point.z

        # Calculate the z1_base tform pillar transform (using unnoised target weld point position).
        weld_point_tform_pillar_center = Pose3(y=+distance_pillar_center_axis_to_weld_point_m)
        z1_base_tform_pillar = Pose3(pos=(z1_base_tform_target_weld_point).pos) * weld_point_tform_pillar_center

        # Apply noise only to the target peduncle's weld point (not affecting pillar or other branches)
        if target_peduncle_x_noise != 0.0 or target_peduncle_y_noise != 0.0 or target_peduncle_z_noise != 0.0:
            # Get current position
            weld_pos = z1_base_tform_target_weld_point.pos.to_array()

            # Apply position noise
            weld_pos[0] += target_peduncle_x_noise
            weld_pos[1] += target_peduncle_y_noise
            weld_pos[2] += target_peduncle_z_noise

            # Create noisy target weld point (keep original rotation)
            z1_base_tform_target_weld_point = Pose3(
                x=weld_pos[0],
                y=weld_pos[1],
                z=weld_pos[2],
                rot=z1_base_tform_target_weld_point.rot,
            )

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
                unnoised_target_weld_point_z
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

        # Color the target branch (which is always the first one) in red and all others in green.
        # Update both mocap and free geoms
        for geom_name in self._branch_geom_names_mocap + self._branch_geom_names:
            geom_id = self.model.geom(geom_name).id
            if geom_name.startswith("branch1_geom"):
                self.model.geom_rgba[geom_id, :] = [1, 0.2, 0.1, 1]  # red
            else:
                self.model.geom_rgba[geom_id, :] = [0.2, 0.9, 0.1, 1]  # all other branches green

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

        # Force re-attachment even if already attached (for reset)
        self._branch1_kinematic_attachment.attach_now(force=True)
        self._branch2_kinematic_attachment.attach_now(force=True)
        self._branch3_kinematic_attachment.attach_now(force=True)
        self._branch4_kinematic_attachment.attach_now(force=True)
        self._branch5_kinematic_attachment.attach_now(force=True)
        self._branch6_kinematic_attachment.attach_now(force=True)

        mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0

    def _key_callback_with_exit_impl(self, keycode: int) -> None:
        """Call this on key presses.

        Press ESC to exit the program. Also execute the key callback function passed to the constructor.
        """
        if keycode == glfw.KEY_ESCAPE:
            self._exit_requested = True
            print("Exiting viewer.")
        self._key_callback_function(keycode)
