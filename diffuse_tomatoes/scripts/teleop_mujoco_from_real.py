"""Teleoperate the simulation with a leader arm."""
import numpy as np

from diffuse_tomatoes.envs.z1_teleop_env import Z1TeleopEnv
from diffuse_tomatoes.scripts.leader_reader import LeaderArmInterface


def run_teleop():
    """Run the teleoperation."""
    env = Z1TeleopEnv()
    leader = LeaderArmInterface()

    try:
        obs, _ = env.reset()
        while True:
            joint_angles = np.array(leader.get_joint_angles())
            action = np.zeros(env.action_space.shape, dtype=np.float64)
            action = np.clip(joint_angles, env.action_space.low, env.action_space.high)
            initial_qpos = joint_angles  # from LeaderArmInterface

            obs, _, terminated, truncated, _ = env.step(action)
            env.render()

            if terminated or truncated:
                obs, _ = env.reset(options={'initial_qpos': np.array(initial_qpos)})

    except KeyboardInterrupt:
        print("Shutting down.")

    finally:
        leader.close()
        env.close()

if __name__ == "__main__":
    run_teleop()
