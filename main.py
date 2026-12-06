import time
import mujoco
import mujoco.viewer
from pathlib import Path
import numpy as np

model_path = Path(__file__).parent / "assets" / "robot.xml"

model = mujoco.MjModel.from_xml_path(str(model_path))
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()