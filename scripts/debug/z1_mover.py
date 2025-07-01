import sys
import os
import mujoco
from mujoco import viewer
import numpy as np
import time

# Load the MJCF model
model_path = os.path.join(os.path.dirname(__file__), "..", "..", "scenes", "unitree_z1", "z1_gripper.xml")
model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

# Get the timestep
dt = model.opt.timestep

# Index of the actuator you want to control (first one)
act_idx = 0

# Get control limits for the first actuator
ctrl_range = model.actuator_ctrlrange[act_idx]
ctrl_min, ctrl_max = ctrl_range
ctrl_center = (ctrl_max + ctrl_min) / 2
ctrl_amp = (ctrl_max - ctrl_min) / 2

# Launch the viewer in passive mode
with viewer.launch_passive(model, data) as v:
    for i in range(10000):  # number of steps
        # Zero all controls
        data.ctrl[:] = 0.0

        # Oscillate only the first actuator
        phase = 0.01 * i
        data.ctrl[act_idx] = ctrl_center + ctrl_amp * np.sin(phase)

        # Step the simulation
        mujoco.mj_step(model, data)

        # Sync viewer
        v.sync()

        # Optional: real-time sleep
        time.sleep(dt)

