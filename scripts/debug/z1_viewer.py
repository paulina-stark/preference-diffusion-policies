import sys
import os
import mujoco
from mujoco import viewer

# Load the MJCF model
model_path = os.path.join(os.path.dirname(__file__), "..", "..", "scenes", "scene.xml")
model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

import numpy as np

# Launch viewer
viewer.launch(model, data)
