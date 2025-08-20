"""A module that provides a MuJoCo environment for replaying recorded trajectories."""

import os

import mujoco
import numcodecs
import numpy as np
from imagecodecs.numcodecs import Jpegxl
from scipy.spatial.transform import Rotation

from external.diffusion_policy.diffusion_policy.common.replay_buffer import ReplayBuffer

from .base_env import BaseEnv

numcodecs.register_codec(Jpegxl)


class Z1ReplayEnv(BaseEnv):
    """A class that provides a MuJoCo environment for replaying recorded trajectories."""

    def __init__(self, zarr_file_path: str):
        """Initialize the replay environment with a trajectory file."""
        super().__init__(os.path.join(os.path.dirname(__file__), "..", "..", "scenes", "scene.xml"))

        self._action_data = self.load_episode_ids_to_actions_and_timestamps_from_zarr_datastore(
            zarr_file_path=zarr_file_path,
        )

        self._episode_id_to_target_poses_for_peduncle = self.calculate_target_poses_for_peduncle(
            self._action_data, "branch1_geom", "gripper_stator_box2"
        )

        self._episode_id = 0

    def _set_peduncle_target_pose(self, episode_id: int):
        """Set the peduncle target pose for the given episode id."""
        peduncle_target_pose = self._episode_id_to_target_poses_for_peduncle[episode_id]

        pillar_pos = np.array([peduncle_target_pose[0] + 0.05, peduncle_target_pose[1] + 0.07, peduncle_target_pose[2]])
        branch1_height_offset = np.random.uniform(-0.1, 0.1)
        branch3_height_offset = np.random.uniform(-0.1, 0.1)
        while abs(branch1_height_offset - branch3_height_offset) < 0.05:
            branch3_height_offset = np.random.uniform(-0.1, 0.1)
        branch1_weld_point_pos = np.array(
            [
                peduncle_target_pose[0] + 0.05,
                peduncle_target_pose[1] + 0.09,
                peduncle_target_pose[2] + branch1_height_offset,
            ]
        )
        branch2_weld_point_pos = np.array(
            [peduncle_target_pose[0] + 0.05, peduncle_target_pose[1] + 0.05, peduncle_target_pose[2] - 0.01]
        )
        branch3_weld_point_pos = np.array(
            [
                peduncle_target_pose[0] + 0.05,
                peduncle_target_pose[1] + 0.09,
                peduncle_target_pose[2] + branch3_height_offset,
            ]
        )

        body_name = "pillar"
        body_id = self.model.body(body_name).id
        self.model.body_pos[body_id] = pillar_pos

        branch1_weld_point_name = "branch1_weld_point"
        branch1_weld_point_id = self.model.body(branch1_weld_point_name).id
        self.model.body_pos[branch1_weld_point_id] = branch1_weld_point_pos
        branch_1_weld_rotation = Rotation.from_euler(
            "xyz", [-90 + np.random.uniform(-10, 10), 0, np.random.uniform(-10, 10)], degrees=True
        ).as_quat(scalar_first=True)
        self.model.body_quat[branch1_weld_point_id] = branch_1_weld_rotation

        branch2_weld_point_name = "branch2_weld_point"
        branch2_weld_point_id = self.model.body(branch2_weld_point_name).id
        self.model.body_pos[branch2_weld_point_id] = branch2_weld_point_pos
        self.model.body_quat[branch2_weld_point_id] = peduncle_target_pose[3:]

        branch3_weld_point_name = "branch3_weld_point"
        branch3_weld_point_id = self.model.body(branch3_weld_point_name).id
        self.model.body_pos[branch3_weld_point_id] = branch3_weld_point_pos
        branch_3_weld_rotation = Rotation.from_euler(
            "xyz", [-90 + np.random.uniform(-10, 10), 0, np.random.uniform(-10, 10)], degrees=True
        ).as_quat(scalar_first=True)
        self.model.body_quat[branch3_weld_point_id] = branch_3_weld_rotation

        joint_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(self.model.njnt)]

        joint_of_branch1_id = joint_names.index("joint_of_branch1")
        branch1_qpos_adr = self.model.jnt_qposadr[joint_of_branch1_id]
        self.data.qpos[branch1_qpos_adr : branch1_qpos_adr + 3] = branch1_weld_point_pos * 10.2
        self.data.qpos[branch1_qpos_adr + 3 : branch1_qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])

        joint_of_branch2_id = joint_names.index("joint_of_branch2")
        branch2_qpos_adr = self.model.jnt_qposadr[joint_of_branch2_id]
        self.data.qpos[branch2_qpos_adr : branch2_qpos_adr + 3] = branch2_weld_point_pos
        self.data.qpos[branch2_qpos_adr] -= 0.1
        self.data.qpos[branch2_qpos_adr + 3 : branch2_qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])

        joint_of_branch3_id = joint_names.index("joint_of_branch3")
        branch3_qpos_adr = self.model.jnt_qposadr[joint_of_branch3_id]
        self.data.qpos[branch3_qpos_adr : branch3_qpos_adr + 3] = branch3_weld_point_pos * 10.2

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
