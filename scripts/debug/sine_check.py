import time
import numpy as np
import matplotlib.pyplot as plt
from diffuse_tomatoes.envs.Z1TeleopEnv import Z1TeleopEnv

CONTROL_HZ = 500            # Control frequency in Hz
CONTROL_DT = 1.0 / CONTROL_HZ
DURATION = 2               # Test duration in seconds
JOINT_INDEX = 2           # Index of joint to test
AMPLITUDE = 0.5             # Amplitude of sine input (rad or Nm)
FREQUENCY = 0.5 * 4            # Frequency in Hz
RENDER_EVERY_N_STEPS = 10  # Reduce render frequency

def run_sine_test():
    env = Z1TeleopEnv()
    obs, _ = env.reset()

    num_steps = int(DURATION * CONTROL_HZ)
    t_vals = np.linspace(0, DURATION, num_steps)
    sine_signal = AMPLITUDE * np.sin(2 * np.pi * FREQUENCY * t_vals)

    qpos_log = []
    qvel_log = []
    ctrl_log = []
    time_log = []

    try:
        for step in range(num_steps):
            t = t_vals[step]
            action = np.zeros(env.model.nu)
            action[JOINT_INDEX] = sine_signal[step]

            obs, _, terminated, truncated, _ = env.step(action)

            # Logging
            qpos_log.append(env.data.qpos[JOINT_INDEX])
            qvel_log.append(env.data.qvel[JOINT_INDEX])
            ctrl_log.append(action[JOINT_INDEX])
            time_log.append(t)

            if step % RENDER_EVERY_N_STEPS == 0:
                env.render()

            if terminated or truncated:
                obs, _ = env.reset()

            #time.sleep(CONTROL_DT)

    except KeyboardInterrupt:
        print("Interrupted by user.")

    finally:
        env.close()
        print("Finished. Plotting...")

        # Plotting
        plt.figure(figsize=(10, 6))
        plt.plot(time_log, ctrl_log, label="Sine Control Input", linestyle='--')
        plt.plot(time_log, qpos_log, label="Joint Position")
        #plt.plot(time_log, qvel_log, label="Joint Velocity")
        plt.xlabel("Time [s]")
        plt.ylabel("Joint State")
        plt.title(f"Joint {JOINT_INDEX} Sine Response")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        plt.savefig("sine_response_joint2_lab_testing.png")
        print("Plot saved to sine_response_joint1.png")

if __name__ == "__main__":
    run_sine_test()
