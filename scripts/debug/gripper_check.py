import time
import numpy as np
import matplotlib.pyplot as plt
from diffuse_tomatoes.envs.MyMujocoEnv import MyMujocoEnv

CONTROL_HZ = 500
CONTROL_DT = 1.0 / CONTROL_HZ
DURATION = 15  # Total test duration (after gripper motion)
GRIPPER_JOINT_INDEX = 6  # jointGripper
AMPLITUDE = 0.5
FREQUENCY = 0.5 * 2
RENDER_EVERY_N_STEPS = 10

# Phase 1: Close gripper slowly
PRESET_START = -0.5
PRESET_END = 0.0
PRESET_SPEED = 0.01  # rad/s

# Phase 2: Sinusoidal movement
SINE_STEPS = int(DURATION * CONTROL_HZ)
SINE_T_VALS = np.linspace(0, DURATION, SINE_STEPS)
SINE_SIGNAL = AMPLITUDE * np.sin(2 * np.pi * FREQUENCY * SINE_T_VALS)

def run_gripper_test():
    env = MyMujocoEnv()
    action = np.zeros(env.model.nu)
    action[GRIPPER_JOINT_INDEX] = -0.7
    qpos = env.data.qpos.copy()
    qpos[:7] = action  # Set initial position for the first 7 joints
    obs, _ = env.reset(options={'initial_qpos': qpos})    
    
    # --- Phase 1: slowly close the gripper ---
    for step in range(6000):
        action = np.zeros(env.model.nu)

        if step < 2000:
            # Linear interpolation from -0.7 to -0.2 over 2000 steps
            interp = -0.7 + (step / 2000.0) * (0.5)  # 0.5 = -0.2 - (-0.7)
        else:
            interp = 0  # hold at final value

        action[GRIPPER_JOINT_INDEX] = interp
        obs, _, terminated, truncated, _ = env.step(action)

        if step % RENDER_EVERY_N_STEPS == 0:
            env.render()

    # --- Phase 2: sinusoidal movement ---
    for step in range(SINE_STEPS):
        t = 2000 + SINE_T_VALS[step]
        action = np.zeros(env.model.nu)
        action[4] = SINE_SIGNAL[step]

        obs, _, terminated, truncated, _ = env.step(action)


        if step % RENDER_EVERY_N_STEPS == 0:
            env.render()

        if terminated or truncated:
            obs, _ = env.reset()

   
if __name__ == "__main__":
    run_gripper_test()
