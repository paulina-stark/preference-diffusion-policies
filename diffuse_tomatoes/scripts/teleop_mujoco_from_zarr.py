"""A module to inject recorded movement data to MuJoCo."""

import mujoco
import numcodecs
import numpy as np
from imagecodecs.numcodecs import Jpegxl

from diffuse_tomatoes.envs.z1_teleop_env import Z1TeleopEnv
from external.diffusion_policy.diffusion_policy.common.replay_buffer import ReplayBuffer

numcodecs.register_codec(Jpegxl)


def create_simulated_episode_ids_to_actions_and_timestamps() -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Create simulated timestamp and trajectory data.

    Returns:
        A mapping from episode ids to tuples of numpy arrays containing the action and timestamp data.
    """
    ret_dict: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    number_of_points = 1000
    open_duration = 120
    timestamps = np.linspace(0, 10, number_of_points).T
    joint_angles_0 = np.linspace(0, 0.2, number_of_points)
    joint_angles_1 = np.concatenate(
        [np.linspace(0, 0.8, int(number_of_points / 2)), np.linspace(0.8, 0, int(number_of_points / 2))]
    )
    joint_angles_2 = np.concatenate(
        [np.linspace(0, -0.8, int(number_of_points / 2)), np.linspace(-0.8, 0, int(number_of_points / 2))]
    )
    joint_angles_3 = np.linspace(0, 0.5, number_of_points)
    joint_angles_4 = np.linspace(0, 0.2, number_of_points)
    joint_angles_5 = np.linspace(0, 0.2, number_of_points) + np.pi / 2.0
    joint_angles_6 = np.linspace(0, 10.2, number_of_points)
    joint_angles_6[int(number_of_points / 2) : int(number_of_points / 2) + open_duration] = 0.0
    joint_angles_6[int(number_of_points / 2) + open_duration : int(number_of_points / 2) + open_duration + 50] = 10.0
    joint_angles_3[int(number_of_points / 2) : int(number_of_points / 2) + open_duration] += 0.2

    joint_angles_a = np.vstack(
        [joint_angles_0, joint_angles_1, joint_angles_2, joint_angles_3, joint_angles_4, joint_angles_5, joint_angles_6]
    ).T
    ret_dict[0] = (joint_angles_a, timestamps)

    joint_angles_b = np.vstack(
        [
            joint_angles_0 - 0.6,
            joint_angles_1,
            joint_angles_2,
            joint_angles_3,
            joint_angles_4,
            joint_angles_5,
            joint_angles_6,
        ]
    ).T
    ret_dict[1] = (joint_angles_b, timestamps)

    return ret_dict


def load_episode_ids_to_actions_and_timestamps_from_zarr_datastore(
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
        trajectory_action = np.asarray(data_zarr[trajectory_action_path][start_within_episode_id:end_within_episode_id])
        trajectory_timestamp = np.asarray(
            data_zarr[trajectory_timestamp_path][start_within_episode_id:end_within_episode_id]
        )
        ret_dict[episode_id] = (trajectory_action, trajectory_timestamp)
    return ret_dict


def run_from_zarr_data(
    action_data: dict[int, tuple[np.ndarray, np.ndarray]],
    normalize_timestamps: bool = True,
    timestamp_speedup_factor: float = 4.0,
):
    """Run the simulated movement from a real recording.

    Args:
        action_data: A mapping from episode ids to robot arm action data.
        timestamps: The corresponding timestamps where these action data points were recorded.
        normalize_timestamps: Whether to subtract the value of the first timestam from all timestamps.
        timestamp_speedup_factor: A value to multiply all timestamps with.
    """
    action_data = {id: (data[0], data[1] / timestamp_speedup_factor) for id, data in action_data.items()}
    if normalize_timestamps:
        action_data = {id: (data[0], data[1] - data[1][0]) for id, data in action_data.items()}

    def find_nearest(array: np.ndarray, value: float) -> int:
        index = int(np.searchsorted(array, value, side="left"))
        if index > 0 and (index == len(array) or abs(value - array[index - 1]) < abs(value - array[index])):
            index -= 1
        return index

    def get_current_action(action_data: np.ndarray, timestamps: np.ndarray, current_timestamp: float) -> np.ndarray:
        index = find_nearest(timestamps, current_timestamp)
        return action_data[index]

    env = Z1TeleopEnv()

    try:
        episode_id_to_target_poses_for_peduncle = env.calculate_target_poses_for_peduncle(
            action_data, "branch1_geom", "gripper_stator_box2"
        )

        obs, _ = env.reset()

        sim_timestamp_offset = 0

        for episode_id, data in action_data.items():
            peduncle_target_pose = episode_id_to_target_poses_for_peduncle[episode_id]
            if peduncle_target_pose is None:
                continue

            plant_x_pos = peduncle_target_pose[0] + 0.1
            plant_y_pos = peduncle_target_pose[1] + 0.15
            plant_z_pos = peduncle_target_pose[2] - 0.4

            pillar_pos = np.array([plant_x_pos, 0.0, 0.3 + plant_z_pos])
            branch1_weld_point_pos = np.array([plant_x_pos, 0.025, 0.35 + plant_z_pos])
            branch2_weld_point_pos = np.array([plant_x_pos, -0.025, 0.4 + plant_z_pos])
            branch3_weld_point_pos = np.array([plant_x_pos, 0.025, 0.5 + plant_z_pos])

            body_name = "pillar"
            body_id = env.model.body(body_name).id
            env.model.body_pos[body_id] = pillar_pos

            branch1_weld_point_name = "branch1_weld_point"
            branch1_weld_point_id = env.model.body(branch1_weld_point_name).id
            env.model.body_pos[branch1_weld_point_id] = branch1_weld_point_pos

            branch2_weld_point_name = "branch2_weld_point"
            branch2_weld_point_id = env.model.body(branch2_weld_point_name).id
            env.model.body_pos[branch2_weld_point_id] = branch2_weld_point_pos

            branch3_weld_point_name = "branch3_weld_point"
            branch3_weld_point_id = env.model.body(branch3_weld_point_name).id
            env.model.body_pos[branch3_weld_point_id] = branch3_weld_point_pos

            joint_names = [mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(env.model.njnt)]

            joint_of_branch1_id = joint_names.index("joint_of_branch1")
            branch1_qpos_adr = env.model.jnt_qposadr[joint_of_branch1_id]
            env.data.qpos[branch1_qpos_adr : branch1_qpos_adr + 3] = branch1_weld_point_pos * 10.2
            env.data.qpos[branch1_qpos_adr + 3 : branch1_qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])

            joint_of_branch2_id = joint_names.index("joint_of_branch2")
            branch2_qpos_adr = env.model.jnt_qposadr[joint_of_branch2_id]
            env.data.qpos[branch2_qpos_adr : branch2_qpos_adr + 3] = branch2_weld_point_pos * 10.2
            env.data.qpos[branch2_qpos_adr + 3 : branch2_qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])

            joint_of_branch3_id = joint_names.index("joint_of_branch3")
            branch3_qpos_adr = env.model.jnt_qposadr[joint_of_branch3_id]
            env.data.qpos[branch3_qpos_adr : branch3_qpos_adr + 3] = branch3_weld_point_pos * 10.2
            env.data.qpos[branch3_qpos_adr + 3 : branch3_qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
            print(env.data.qpos)

            env.reattach_all_welds()

            # Wait until the welds have moved to their attachment points.
            for _ in range(200):
                obs, _, terminated, truncated, _ = env.step(np.array([0.0] * 7))
                env.render()

            while True:
                joint_angle_data, timestamps = data[0], data[1]
                current_sim_timestamp = env.get_current_time()
                adatped_sim_time = current_sim_timestamp - sim_timestamp_offset
                joint_angles = get_current_action(joint_angle_data, timestamps, adatped_sim_time).tolist()
                joint_angles[-2] -= np.pi / 2.0
                joint_angles[-1] = 0.05 if joint_angles[-1] < 0.01 else 0.0

                action = np.clip(joint_angles, env.action_space.low, env.action_space.high)

                obs, _, terminated, truncated, _ = env.step(action)
                env.render()

                if adatped_sim_time > timestamps[-1]:
                    print("Just finished episode", episode_id)
                    sim_timestamp_offset = current_sim_timestamp
                    break

                if terminated or truncated:
                    obs, _ = env.reset(options={"initial_qpos": np.array(joint_angles)})
    except KeyboardInterrupt:
        print("Shutting down.")
    finally:
        env.close()


if __name__ == "__main__":
    zarr_path = "/data/datasets/umi/2025.07.25_lab_recording_varying_depth/umi_dataset/train/umi_dataset.zarr.zip"
    # action_data = load_episode_ids_to_actions_and_timestamps_from_zarr_datastore(zarr_path)
    action_data = create_simulated_episode_ids_to_actions_and_timestamps()
    run_from_zarr_data(action_data)
