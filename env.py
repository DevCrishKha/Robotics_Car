import gymnasium as gym 
from gymnasium import spaces
import mujoco
import numpy as np
from pathlib import Path 
import random

model_path = Path(__file__).parent / "assets" / "robot.xml"

#         ANYTHING ELSE 
#       TO BE DECLARED GLOBALLY


class RobotEnv(gym.Env):
    #----------------------------------------------------------------------------------
    #                   .__init__(self)
    #
    #           <{<< Gymnasium Env __init__() >>}>
    #-----------------------------------------------------------------------------------
    def __init__(self):
        super().__init__()

        '''
        Model
        Data
        step_count = 0
        target_coordinates -> Anything you want to give from outside to the neural network
        All the inputs to the neural network needs to be defined here as attributes self.something
        Define these inside initialization
        '''

        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)

        #--------------------------------------------------------
        #               Action space
        #      The output from the Neural Network
        #--------------------------------------------------------
        self.action_space = spaces.Box(
            shape = (2,),
            low = -1,
            high = 1,
            dtype = np.float32
        )

        #--------------------------------------------------------
        #               Observation Space
        #         The input to the Neural Network
        #--------------------------------------------------------
        self.observation_space = spaces.Box(
            shape = (13,),
            low = -np.inf,
            high = np.inf,
            dtype = np.float32
        )

        # ✅ Run mj_forward so site xpos is computed before reading end_effector and distance
        mujoco.mj_forward(self.model, self.data)

        self.chassis_id = self.model.body("chassis").id  
        self.target_id = self.model.body("target").id
        self.front_right_id = self.model.body("front_right_wheel").id
        self.rear_right_id = self.model.body("rear_right_wheel").id

        car_vector = self.data.xpos[self.front_right_id] - self.data.xpos[self.rear_right_id]
        target_vector = self.data.xpos[self.target_id] - self.data.xpos[self.chassis_id]

        self.distance = np.positive(np.linalg.norm(car_vector[:2] - target_vector[:2]))

        self.angle = np.positive(get_angle_between(car_vector, target_vector))

        self.old_distance = self.distance  

        self.step_distance = self.old_distance - self.distance

    #           </{<< Gymnasium Env __init__() >>}>
    #------------------------------------------------------------------------------------


    #-------------------------------------------------------
    #                  .reset()
    #
    #             <{<< .reset() >>}>
    #-------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0

        '''
            Define rest of the things to create a new episode here
        '''
        x, y = get_random_point()
        self.model.body("target").pos = np.array([x, y, 0.05])

        observation = self.get_observation() 

        return observation, {}
    
    #               </{<< .reset() >>}>
    #-------------------------------------------------------


    #-------------------------------------------------------
    #             .step()
    #
    #       <{<< .step() >>}>
    #-------------------------------------------------------
    def step(self, action):

        '''
            NN actions to both front wheels
        '''
        self.data.ctrl[0] = action[0]*8
        self.data.ctrl[1] = action[1]*8

        # Recording previous distance as distance is re-calculated after the SIM runs
        self.old_distance = self.distance
        '''DO NOT WORRY ABOUT get_observation() TO GET old data as it gather from self.data 
           in realtime nothing old that we forgot to update'''

        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

        ''' 
            CALCULATE ALL THE REWARDS AFTER YOU RUNNING mj_steps
        '''
        car_vector = self.data.xpos[self.front_right_id] - self.data.xpos[self.rear_right_id]
        target_vector = self.data.xpos[self.target_id] - self.data.xpos[self.chassis_id]

        self.distance = np.positive(np.linalg.norm(car_vector[:2] - target_vector[:2]))

        self.angle = np.abs(get_angle_between(car_vector, target_vector))

        self.step_distance = self.old_distance - self.distance

        reward = -self.angle
        
        # When angle < 0.2 add reward as distance closes & motivate motors to move in same direction
        if self.angle <= 0.05:
            reward += 5
            print(f"\nAngle < 0.02")
            reward += self.step_distance
            reward -= np.abs(action[0] - action[1])*2
            reward += np.abs(action[0] + action[1])*4
        # When angle > 0.2 motivate motors to move in opposite direction 
        else:
            reward += np.abs(action[0] - action[1])

        print(f"step_count: {self.step_count}, angle-reward: {-self.angle}, spin-torque-reward: {np.abs(action[0] - action[1])}, forward-torque-reward: {np.abs(action[0] + action[1])}, reward: {reward}")
        
        '''
            TERMINATED CONDITION
        '''
        if self.distance < 0.5:
            reward += 100
            terminated = True
        else:
            terminated = False

        '''
            TRUNCATED CONDITION
        '''
        if self.step_count >= 1000: 
            truncated = True 
        else:
            truncated = False

        self.step_count += 1
        observation = self.get_observation()
        return observation, reward, terminated, truncated, {}
    #     </{<< .step() >>}>
    #-------------------------------------------------------------


    #-------------------------------------------------------------
    #           .get_observation()
    #
    #       <{<< .get_obsrvation() >>}>
    #-------------------------------------------------------------
    def get_observation(self):
        return np.concatenate([
            np.array([self.data.actuator_force[0], self.data.actuator_force[1]], dtype=np.float32),
            self.data.xpos[self.chassis_id][:2],
            self.data.xpos[self.target_id][:2],
            np.array([self.angle, self.distance, self.step_distance], dtype=np.float32),
            self.data.xpos[self.front_right_id][:2] - self.data.xpos[self.rear_right_id][:2],   # Car Vector
            self.data.xpos[self.target_id][:2] - self.data.xpos[self.chassis_id][:2]    # Target Vector
        ]).astype(np.float32)

    #     </{<< .get_obsrvation() >>}>
    #-------------------------------------------------------------


#-------------------------------------------------------------
#           Additional Methods()
#
#       <{<< Additional Methods >>}>
#-------------------------------------------------------------
def get_random_point():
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
#   ADD ADDITIONAL METHODS HERE
#  FOR RANDOM TARGETS ETC
#

if __name__ == "__main__":
    import my_mqtt_client
    import time

    my_mqtt_client.configure(topic="mjcf/update")
    while True:
        x, y = get_random_point()
        payload = {
            "body": {
                "target": {
                    "pos": [x, y, 0.3],
                    "size": [0.2, 0.22, 0.3],
                }
            }
        }
        my_mqtt_client.send_json(payload)
        time.sleep(0.5)

#     </{<< Additional Methods | For random target, etc >>}>
#-------------------------------------------------------------