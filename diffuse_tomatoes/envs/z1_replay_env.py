"""A module that provides a MuJoCo environment for replaying recorded trajectories."""

import os

import mujoco
import numcodecs
import numpy as np
from imagecodecs.numcodecs import Jpegxl
from scipy.spatial.transform import Rotation

from external.diffusion_policy.diffusion_policy.common.replay_buffer import ReplayBuffer

from ..geometry.pose3 import Pose3
from .base_env import BaseEnv

numcodecs.register_codec(Jpegxl)
np.random.seed(1)


class Z1ReplayEnv(BaseEnv):
    """A class that provides a MuJoCo environment for replaying recorded trajectories."""

    def __init__(self, zarr_file_path: str):
        """Initialize the replay environment with a trajectory file."""
        super().__init__(os.path.join(os.path.dirname(__file__), "..", "..", "scenes", "scene.xml"))

        self._action_data = self.load_episode_ids_to_actions_and_timestamps_from_zarr_datastore(
            zarr_file_path=zarr_file_path,
        )

        self._episode_id_to_target_poses_for_peduncle = self.calculate_target_poses_for_peduncle(
            self._action_data, "gripper_stator_box2"
        )

        self._episode_id = 0

    def _set_peduncle_target_pose(self, episode_id: int):
        """Set the peduncle target pose for the given episode id."""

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

        # Define the object names.
        pillar_geom_name = "pillar"
        weld_point_geom_names = ["branch1_weld_point", "branch2_weld_point", "branch3_weld_point"]
        branch_geom_names = ["branch1_geom", "branch2_geom", "branch3_geom"]
        branch_joint_names = ["joint_of_branch1", "joint_of_branch2", "joint_of_branch3"]

        # TODO: cstrobel: make some peduncles move to the side and randomize the unwanted peduncle's poses
        # Define the configuration values.
        total_number_of_branches = 1
        gripping_x_offset_m = 0.05
        gripping_y_offset_m = -0.05
        gripping_z_offset_m = -0.02
        branch_nominal_z_distance_m = 0.2
        branch_position_variation_m = 0.05
        branch_rotation_variation_deg = 5
        distance_pillar_center_axis_to_weld_point_m = 0.0275
        probability_of_branch_looking_to_right_of_pillar = 0.7
        branch_free_joint_initial_distance_m = 0.12

        z1_base_tform_gripping_pose_numpy = self._episode_id_to_target_poses_for_peduncle[episode_id]
        if z1_base_tform_gripping_pose_numpy is None:
            raise RuntimeError(f"Could not find grippingpose for episode {episode_id}!")

        # Normalize the quaternion.
        z1_base_tform_gripping_pose_rotation = Rotation.from_quat(
            z1_base_tform_gripping_pose_numpy[3:7], scalar_first=True
        ).as_quat(scalar_first=False)
        z1_base_tform_gripping_pose = Pose3(
            x=z1_base_tform_gripping_pose_numpy[0],
            y=z1_base_tform_gripping_pose_numpy[1],
            z=z1_base_tform_gripping_pose_numpy[2],
            rx=z1_base_tform_gripping_pose_rotation[0],
            ry=z1_base_tform_gripping_pose_rotation[1],
            rz=z1_base_tform_gripping_pose_rotation[2],
            w=z1_base_tform_gripping_pose_rotation[3],
        )

        # Calculate the z1_base tform to-be-gripped branch weld point transform.
        z1_base_tform_target_weld_point = z1_base_tform_gripping_pose * Pose3(
            x=gripping_x_offset_m, y=gripping_z_offset_m, z=gripping_y_offset_m
        )

        # Calculate the z1_base tform pillar transform.
        weld_point_tform_pillar_center = Pose3(y=+distance_pillar_center_axis_to_weld_point_m)
        z1_base_tform_pillar = Pose3(pos=(z1_base_tform_target_weld_point).pos) * weld_point_tform_pillar_center

        # Calculate the z1_base tform unused branches' weld point transforms (all but the first one).
        z1_base_tform_unused_weld_points = []
        for i in range(len(weld_point_geom_names[1:])):
            x = z1_base_tform_pillar.x
            y = (
                z1_base_tform_pillar.y + distance_pillar_center_axis_to_weld_point_m
                if np.random.rand(1) > probability_of_branch_looking_to_right_of_pillar
                else z1_base_tform_pillar.y - distance_pillar_center_axis_to_weld_point_m
            )
            z = (
                z1_base_tform_target_weld_point.z
                + ((i % 2) - 0.5) * 2 * branch_nominal_z_distance_m
                + (np.random.rand(1) - 0.5) * 2 * branch_position_variation_m
            )
            rx = 90 + (np.random.rand(1) - 0.5) * 2 * branch_rotation_variation_deg
            ry = (np.random.rand(1) - 0.5) * 2 * branch_rotation_variation_deg
            rz = (np.random.rand(1) - 0.5) * 2 * branch_rotation_variation_deg
            z1_base_tform_unused_weld_points.append(
                Pose3(x=float(x), y=float(y), z=float(z), rx=float(rx), ry=float(ry), rz=float(rz), degrees=True)
            )

        # Color the target branch (which is always the first one) in red and all others in green.
        for i, peduncle_name in enumerate(branch_geom_names):
            geom_id = self.model.geom(peduncle_name).id
            if i == 0:
                self.model.geom_rgba[geom_id, :] = [1, 0, 0, 1]
            else:
                self.model.geom_rgba[geom_id, :] = [0, 1, 0, 1]

        set_z1_base_tform_geom_pose(pillar_geom_name, z1_base_tform_pillar)
        set_z1_base_tform_geom_pose(weld_point_geom_names[0], z1_base_tform_target_weld_point)
        set_z1_base_tform_free_joint_pose(
            branch_joint_names[0],
            z1_base_tform_target_weld_point * Pose3(z=branch_free_joint_initial_distance_m, rx=90, degrees=True),
        )
        for weld_point_geom_name, z1_base_tform_unused_weld_point in zip(
            weld_point_geom_names[1:], z1_base_tform_unused_weld_points
        ):
            set_z1_base_tform_geom_pose(weld_point_geom_name, z1_base_tform_unused_weld_point)

        for branch_joint_name, z1_base_tform_branch_joint in zip(
            branch_joint_names[1:], z1_base_tform_unused_weld_points
        ):
            distance = branch_free_joint_initial_distance_m
            if z1_base_tform_branch_joint.y > z1_base_tform_pillar.y:
                distance *= -1
            set_z1_base_tform_free_joint_pose(
                branch_joint_name,
                z1_base_tform_branch_joint * Pose3(z=distance, rx=90, degrees=True),
            )

        """x_offset = 0.05
        y_offset = 0.1
        z_offset = -0.235 + peduncle_to_grab * peduncle_z_distance
        plant_x_pos = peduncle_target_pose[0] + x_offset
        plant_y_pos = (
            peduncle_target_pose[1] + y_offset if peduncle_target_pose[1] < 0 else peduncle_target_pose[1] - y_offset
        )
        plant_y_pos = peduncle_target_pose[1] + y_offset
        plant_z_pos = peduncle_target_pose[2] + z_offset"""

        """peduncle_rotation = np.array([0.0, 0.0, 0.0, 1.0])

        z1_base_tform_hook_closed_pose = Pose3(
            x=z1_base_tform_gripping_pose[0],
            y=z1_base_tform_gripping_pose[1],
            z=z1_base_tform_gripping_pose[2],
            rx=peduncle_rotation[0],
            ry=peduncle_rotation[1],
            rz=peduncle_rotation[2],
            w=peduncle_rotation[3],
        )
        weld_point_tform_branch_initial_pose = Pose3(x=1)"""

        """pillar_pos = np.array([plant_x_pos, plant_y_pos, 0.3 + plant_z_pos])
        branch1_weld_point_pos = np.array(
            [
                plant_x_pos,
                -0.025 + plant_y_pos,
                1 * peduncle_nominal_z_distance + plant_z_pos - 2 * peduncle_to_grab * peduncle_nominal_z_distance,
            ]
        )
        branch2_weld_point_pos = np.array(
            [
                plant_x_pos,
                -0.025 + plant_y_pos,
                2 * peduncle_nominal_z_distance + plant_z_pos - 2 * peduncle_to_grab * peduncle_nominal_z_distance,
            ]
        )
        branch3_weld_point_pos = np.array(
            [
                plant_x_pos,
                -0.025 + plant_y_pos,
                3 * peduncle_nominal_z_distance + plant_z_pos - 2 * peduncle_to_grab * peduncle_nominal_z_distance,
            ]
        )"""

        """joint_of_branch1_id = joint_names.index("joint_of_branch1")
        branch1_qpos_adr = self.model.jnt_qposadr[joint_of_branch1_id]
        self.data.qpos[branch1_qpos_adr : branch1_qpos_adr + 3] = (
            Pose3(z=1 * peduncle_nominal_z_distance - 2 * peduncle_to_grab * peduncle_nominal_z_distance)
            * z1_base_tform_hook_closed_pose
            * hook_closed_pose_tform_weld_point
            * weld_point_tform_branch_initial_pose
        ).pos.to_array()
        # self.data.qpos[branch1_qpos_adr + 3 : branch1_qpos_adr + 7] = peduncle_rotation

        joint_of_branch2_id = joint_names.index("joint_of_branch2")
        branch2_qpos_adr = self.model.jnt_qposadr[joint_of_branch2_id]
        self.data.qpos[branch2_qpos_adr : branch2_qpos_adr + 3] = (
            Pose3(z=2 * peduncle_nominal_z_distance - 2 * peduncle_to_grab * peduncle_nominal_z_distance)
            * z1_base_tform_hook_closed_pose
            * hook_closed_pose_tform_weld_point
            * weld_point_tform_branch_initial_pose
        ).pos.to_array()
        # self.data.qpos[branch2_qpos_adr + 3 : branch2_qpos_adr + 7] = peduncle_rotation

        joint_of_branch3_id = joint_names.index("joint_of_branch3")
        branch3_qpos_adr = self.model.jnt_qposadr[joint_of_branch3_id]
        self.data.qpos[branch3_qpos_adr : branch3_qpos_adr + 3] = (
            Pose3(z=3 * peduncle_nominal_z_distance - 2 * peduncle_to_grab * peduncle_nominal_z_distance)
            * z1_base_tform_hook_closed_pose
            * hook_closed_pose_tform_weld_point
            * weld_point_tform_branch_initial_pose
        ).pos.to_array()
        # self.data.qpos[branch3_qpos_adr + 3 : branch3_qpos_adr + 7] = peduncle_rotation"""

        self.reattach_all_welds()

        # Wait until the welds have moved to their attachment points.
        self.data.ctrl[:] = np.array([0.0] * 7)
        mujoco.mj_step(self.model, self.data, nstep=800)

        self.data.time = 0.0

    def load_episode_ids_to_actions_and_timestamps_from_zarr_datastore(
        self,
        zarr_file_path: str,
        trajectory_action_path: str = "action.robot0_joints_pos",
        trajectory_timestamp_path: str = "state.timestamp",
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Load timestamp and trajectory from zarr datastore.

        Args:
            zarr_file_path: The zarr datastore file path.
            trajectory_action_path: The pathon within the zarr datastore to the trajectory action data.
            trajectory_state_path: The pathon within the zarr datastore to the trajectory state data.
            trajectory_timestamp_path: The pathon within the zarr datastore to the timestamp data.

        Returns:
            A mapping from episode ids to tuples of numpy arrays containing the action and timestamp data.
        """
        ret_dict: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        data_zarr = ReplayBuffer.create_from_path(zarr_file_path)
        episode_ends = data_zarr.episode_ends[:]
        for episode_id in range(len(episode_ends)):
            start_within_episode_id = 0 if episode_id == 0 else episode_ends[episode_id - 1]
            end_within_episode_id = episode_ends[episode_id]
            trajectory_action = np.asarray(
                data_zarr[trajectory_action_path][start_within_episode_id:end_within_episode_id]
            )
            trajectory_timestamp = np.asarray(
                data_zarr[trajectory_timestamp_path][start_within_episode_id:end_within_episode_id]
            )
            ret_dict[episode_id] = (trajectory_action, trajectory_timestamp)
        return ret_dict

    def reset(self):
        """Reset the environment and return the initial observation."""
        obs, info = super().reset()
        self._set_peduncle_target_pose(self._episode_id)
        return obs, info

    def step(self, action, nstep=1):
        """Take a step in the environment using the provided action."""
        if len(action) == 0:
            obs = self._get_obs()
            terminated = True
            truncated = False
            self._episode_id += 1
            return obs, 0.0, terminated, truncated, {}
        else:
            obs, reward, terminated, truncated, info = super().step(action, nstep=nstep)
            terminated = False
            truncated = False
            return obs, reward, terminated, truncated, info

    def _get_obs(self):
        """Get the current observation from the environment."""
        obs = super()._get_obs()
        obs["timestamp"] = np.array((self.data.time,), dtype=np.float32)
        return obs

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

    def calculate_target_poses_for_peduncle(
        self, arm_movement_data: dict[int, tuple[np.ndarray, np.ndarray]], hook_geom_name: str
    ) -> dict[int, np.ndarray | None]:
        """Return the pose the target peduncle should be in such that it is grasped by the gripper.

        Args:
            arm_movement_data: A mapping from episode ids to the Z1 trajectory data recording.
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
