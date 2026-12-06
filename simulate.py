import mujoco
import mujoco.viewer
import numpy as np
import time
from pathlib import Path
from stable_baselines3 import PPO

model_path = Path(__file__).parent / "assets" / "robot.xml"


#---------------------------------------------------------------------------------------------
#                 Defining the entiites
#               
#               <{<< Global Entities >>}>
#---------------------------------------------------------------------------------------------

model = mujoco.MjModel.from_xml_path(str(model_path))
data = mujoco.MjData(model)

NN = PPO.load("PPO_Robot_4.zip")

#
#   DEFINE GLOBAL VARIABLES AND MJCF ENTITIES HERE
#        ALSO DEFINE DEFAULT ENTITIES HERE
#
forward = 0
turn = 0

#
#       DEFINE EXTRA FUNCTIONS HERE
#    LIKE CREATING RANDOM TARGET OR ETC
#
def get_random_target(model, data):
    pass


def get_observation(model, data, target, forward, turn, etc):
    
    return np.concatenate([
    #    
    # DEFINE OTHER INPUTS TO THE NN HERE
    #    
        np.array([etc])

    ], dtype=np.float32)

#               </{<< Global Entities >>}> 
#-------------------------------------------------------------------------------------------------

# <{<< Viewer loop() >>}>
with mujoco.viewer.launch_passive(model, data) as viewer:
    step_count = 0
    target, old_distance = get_random_target(Max_Dist=10)
    observation = get_observation(model, data)

    while viewer.is_running():

        action, _ = NN.predict(observation, deterministic=True)

        #
        #   ASSIGN action to data.ctrl[] HERE
        #

        for _ in range(10):
            mujoco.mj_step(model, data)

        step_count += 1

        #
        #   COMPUTE R_progress OR ANY OTHER VALUE AFTER THE SIMULATION RUNs
        #          WHICH THE NN NEEDS AS INPUT IN THE NEXT ROUND 
        #      LIKE old_Distance - current_distance, R_Progress, etc
        #

        # Reset after terminated or truncated
        distance = 0
        if step_count >= 300 or np.linalg.norm(distance) <= 0.05:
            mujoco.mj_resetData(model, data)
            target, old_distance = get_random_target(model, data)
            step_count = 0

        viewer.sync()
        time.sleep(0.002*10)


# </{<< Viewer loop() >>}>