import time
import numpy as np
from diffuse_tomatoes.envs.MyMujocoEnv import MyMujocoEnv
from diffuse_tomatoes.scripts.leader_reader import LeaderArmInterface

def run_teleop():
    env = MyMujocoEnv()
    leader = LeaderArmInterface()

    try:
        obs, _ = env.reset()
        while True:
            joint_angles = np.array(leader.get_joint_angles())
            print("Joint angles [rad]:", [round(joint_angles[i], 3) for i in range(len(joint_angles))])
            action = np.zeros(env.action_space.shape, dtype=np.float64)
            action = np.clip(joint_angles, env.action_space.low, env.action_space.high)
            initial_qpos = joint_angles  # from LeaderArmInterface

            obs, _, terminated, truncated, _ = env.step(action)
            print("Observation:", [round(x, 3) for x in obs[0:7]])
            env.render()
            time.sleep(env.model.opt.timestep)

            if terminated or truncated:
                obs, _ = env.reset(options={'initial_qpos': np.array(initial_qpos)})

    except KeyboardInterrupt:
        print("Shutting down.")

    finally:
        leader.close()
        env.close()

if __name__ == "__main__":
    run_teleop()
