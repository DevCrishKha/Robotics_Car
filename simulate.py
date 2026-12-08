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
#       DEFINE EXTRA FUNCTIONS HERE
#    LIKE CREATING RANDOM TARGET OR ETC
#
def get_random_target():
    theta = np.random.uniform(0, 2 * np.pi)
    r = np.sqrt(np.random.uniform(2**2, 5**2))  # uniform in r²
    x = r * np.sin(theta)
    y = r * np.cos(theta)
    return x, y


def get_angle_between(v1, v2):
    a = v1[:2]
    b = v2[:2]
    """Guard against zero-length vectors:"""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    """Signed angle from a to b in radians, (-π, π]."""
    cos_theta = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    sin_theta = a[0] * b[1] - a[1] * b[0]  # 2D cross product
    return np.arctan2(sin_theta, cos_theta)

#
#   DEFINE GLOBAL VARIABLES AND MJCF ENTITIES HERE
#        ALSO DEFINE DEFAULT ENTITIES HERE
#
chassis_id = model.body("chassis").id  
target_id = model.body("target").id
front_right_id = model.body("front_right_wheel").id
rear_right_id = model.body("rear_right_wheel").id

car_vector = data.xpos[front_right_id] - data.xpos[rear_right_id]
target_vector = data.xpos[target_id] - data.xpos[chassis_id]

distance = np.positive(np.linalg.norm(car_vector[:2] - target_vector[:2]))

angle = np.positive(get_angle_between(car_vector, target_vector))

old_distance = distance  

step_distance = old_distance - distance

# GET OBSERFVATION
def get_observation(model, data):
    return np.concatenate([
        np.array([data.actuator_force[0], data.actuator_force[1]], dtype=np.float32),
        data.xpos[chassis_id][:2],
        data.xpos[target_id][:2],
        np.array([angle, distance, step_distance], dtype=np.float32),
        data.xpos[front_right_id][:2] - data.xpos[rear_right_id][:2],   # Car Vector
        data.xpos[target_id][:2] - data.xpos[chassis_id][:2]    # Target Vector
    ]).astype(np.float32)

#               </{<< Global Entities >>}> 
#-------------------------------------------------------------------------------------------------

# <{<< Viewer loop() >>}>
with mujoco.viewer.launch_passive(model, data) as viewer:
    step_count = 0
    target = get_random_target()
    observation = get_observation(model, data)

    while viewer.is_running():

        action, _ = NN.predict(observation, deterministic=True)
        #
        #   ASSIGN action to data.ctrl[] HERE
        #
        data.ctrl[0] = action[0]*8
        data.ctrl[1] = action[1]*8

        for _ in range(10):
            mujoco.mj_step(model, data)

        step_count += 1


        ''' 
            CALCULATE ALL THE REWARDS & PROGRESS AFTER SIM runs
        '''
        car_vector = data.xpos[front_right_id] - data.xpos[rear_right_id]
        target_vector = data.xpos[target_id] - data.xpos[chassis_id]

        distance = np.positive(np.linalg.norm(car_vector[:2] - target_vector[:2]))

        angle = np.abs(get_angle_between(car_vector, target_vector))

        step_distance = old_distance - distance

        print("step_count: ", step_count)


        '''
        Termination Truncation
        '''
        if step_count >= 1000 or distance < 0.5:
            mujoco.mj_resetData(model, data)
            mujoco.mj_forward(model, data)
            x, y = get_random_target()
            model.body("target").pos = np.array([x, y, 0.05])
            step_count = 0

        viewer.sync()
        time.sleep(0.002*10)


# </{<< Viewer loop() >>}>