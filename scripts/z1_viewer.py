import mujoco
from mujoco import viewer

# Path to your MJCF model
model_path = "/home/paulina/mujoco/mujoco_menagerie/unitree_z1/scene.xml"

# Load the model
model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

import numpy as np

# Launch viewer
viewer.launch(model, data)
