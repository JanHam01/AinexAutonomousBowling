# ainex_walking

Walking controller of the AiNex. The node `walking_node` runs on your PC. It turns velocity
commands on `/cmd_vel` into joint commands for the legs and streams them to the robot.

## Run

Start the robot as usual. Then, in a terminal of your workspace:

```bash
source setup_ws.sh --robot-id x
ros2 run ainex_walking walking_node
```

In a second terminal, activate the walking and send commands, for example with the keyboard:

```bash
ros2 service call /activate_walking std_srvs/srv/Empty
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

- `activate_walking` moves the robot to the walking ready pose in 3 s. Commands sent before
  the node prints `Walking activated, ready for cmd_vel` are ignored.
- Run only **one** walking node per robot.
- While walking, the node commands the legs and the shoulder pitch joints in every cycle. On
  `activate_walking` it also sets the joints of `init_posture` once (see below). Do not
  command these joints from other nodes at the same time.
- `/walking/is_walking` (`std_msgs/Bool`) tells whether the robot is walking. It is latched:
  subscribe with transient local durability to get the current state when your node starts.

## Parameters

All walking parameters are in `config/walking_param.yaml`. After a change, rebuild the workspace
and restart the node. Change one value at a time, in small steps, and hold the robot when you
try a new value.

| Parameter | Meaning |
| --- | --- |
| `init_posture` | Arm, gripper and head joints of the walking ready pose [rad]. Comment out the head and gripper joints if another node of yours commands them. |
| `init_posture_duration` | Time to move to the ready pose on `activate_walking` [s]. Keep it slow. |
| `init_z_offset` | Body height: how far the body is lowered from straight legs [m]. Also changed at runtime with `/increase_body_height` and `/decrease_body_height`. |
| `z_move_amplitude` | Step height: how high the feet are lifted [m]. Also changed at runtime with `/increase_step_height` and `/decrease_step_height`. |
| `period_time` | Length of one gait cycle (two steps). Larger values give slower steps. |
| `hip_pitch_offset` | Forward lean of the upper body [deg]. |
| `y_swap_amplitude` | Sideways sway of the body [m], shifts the weight onto the standing foot. |
| `arm_swing_gain` | Arm swing while walking forward or backward. 0: no arm swing. |
| `max_step_xy`, `max_step_angle` | Size of the steps at a `/cmd_vel` command of 1.0: foot amplitude in x and y [m] and turn per step [deg]. Larger values give longer steps. |
| `body_height_step`, `body_height_range` | How much one message on `/increase_body_height` or `/decrease_body_height` changes `init_z_offset`, and its limits [m]. |
| `step_height_step`, `step_height_range` | How much one message on `/increase_step_height` or `/decrease_step_height` changes `z_move_amplitude`, and its limits [m]. |

Leave the other parameters as they are.
