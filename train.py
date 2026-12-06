# <{<< Training >>}>
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_util import make_vec_env
import mujoco.viewer as viewer

from env import RobotEnv

# Create 4 parallel environments for faster, more diverse training
env = make_vec_env(lambda: Monitor(RobotEnv()), n_envs=4)

model = PPO(
    policy="MlpPolicy",
    env=env, 
    verbose=1,
)

#
#   THE SIMULATION CODE DIFFERS HERE
#

# model.learn(total_timesteps=10_00_000)

# model.save("PPO_Robot")

# print("✅ Done Training.")

# </{<< Training >>}>

# <{<< Training With Simulation >>}>

with viewer.launch_passive(env.envs[0].unwrapped.model, env.envs[0].unwrapped.data) as passive_viewer:
# with viewer.launch_passive(env.unwrapped.model, env.unwrapped.data) as passive_viewer:

    # Wrap step so the viewer picks up every new state
    original_step = env.step

    def step_with_sync(action):
        # obs, reward, terminated, truncated, info = original_step(action)
        obs, reward, dones, info = original_step(action)
        if passive_viewer.is_running():
            passive_viewer.sync()          # <-- pushes updated MjData to the render thread
        return obs, reward, dones, info

    env.step = step_with_sync

    model.learn(total_timesteps=1000000)

model.save("PPO_Robot_3")
print("✅ Done Training.")

# </{<< Training With Simulation >>}>
