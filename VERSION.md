In this version:
1. We are adding angle-reward along with its actuator-force reward first
   Then as angle < 0.2 we add distance-step-reward & actuatorf-force reward

2. Then as distance < 0.5 give huge reward +100

3. mj_steps = 10
   total env.steps() = 1000

4. Name PPO_Robot_3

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