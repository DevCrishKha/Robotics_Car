In this version:
0. Observation space is increased by 4 car-vector and target-vector is added 
   The positive reward for forward-movement torque is increase by *4

1. We are adding angle-reward along with its actuator-force reward first
   Then as angle < 0.2 we add positive step-distance-reward & negative actuatorf-force reward for spin to motivated it not to spin and inc the angle after angle is decreased.

2. Then as distance < 0.5 give huge reward +100

3. mj_steps = 10
   total env.steps() = 1000

4. total_timesteps = 1500000
   n_evs = 5

5. Name PPO_Robot_4 (Sorry the last version is PPO_Robot not PPO_Robot_3)

Calculating distance-step-reward

```python
# Recording previous distance as distance is re-calculated after the SIM runs
   self.old_distance = self.distance
   '''DO NOT WORRY ABOUT get_observation() TO GET old data as it gather from self.data 
      in realtime nothing old that we forgot to update'''

      ...
      ...

      reward += self.old_distance - self.distance  #After SIM runs
```