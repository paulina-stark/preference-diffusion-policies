import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import time

import numpy as np

from diffuse_tomatoes.envs.z1_teleop_env import Z1TeleopEnv


def run_oscillating_test():
    env = Z1TeleopEnv()
    obs, _ = env.reset()

    dt = env.model.opt.timestep
    act_idx = 0
    ctrl_min, ctrl_max = env.model.actuator_ctrlrange[act_idx]
    ctrl_center = (ctrl_max + ctrl_min) / 2
    ctrl_amp = (ctrl_max - ctrl_min) / 2

    for i in range(5000):
        phase = 0.01 * i
        action = np.zeros(env.action_space.shape[0])
        action[act_idx] = ctrl_center + ctrl_amp * np.sin(phase)

        obs, reward, terminated, truncated, _ = env.step(action)

        env.render()
        time.sleep(dt)

    env.close()


def run_static_test():
    env = Z1TeleopEnv()
    obs, _ = env.reset()

    for i in range(5000):
        action = np.zeros(env.action_space.shape[0])
        obs, reward, done, _ = env.step(action)

        env.render()
        time.sleep(env.model.opt.timestep)

    env.close()


if __name__ == "__main__":
    run_oscillating_test()
    # run_static_test()
