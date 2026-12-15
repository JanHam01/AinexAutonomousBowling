# Perception interface (Group E, robot bowling)

The game logic (state machine / behavior tree) talks to perception **only**
through the topics, services and TF frames below. Everything else inside
perception may change without affecting the other modules.

## Frames (REP 103: x forward, y left, z up, metres)

| Frame | Origin | Published by |
|---|---|---|
| `lane` | On the table, on the lane centreline, level with the start marker. x points down the lane to the pins. Fixed. | static transform from `lane_marker` (measured once) |
| `lane_marker` | Centre of the ArUco marker lying flat next to the lane start | static |
| `base_footprint` | Floor point between the robot's feet, x forward | perception: `lane -> base_footprint` from the marker |
| `camera_optical_frame` | Robot camera | robot description |
| `rack` (optional) | Head-pin slot (pin 1) of the holder, x down the lane | static (holder is fixed), or a second marker |

Pin slot positions are fixed by the holder and stored in
`bowling_perception/config/rack_layout.yaml` (measured once in the `rack` frame).

## Topics (perception publishes)

| Topic | Type | Rate | Meaning |
|---|---|---|---|
| `/perception/robot_pose` | `geometry_msgs/PoseStamped` (frame `lane`) | while the marker is seen | robot `base_footprint` in the lane; also on TF |
| `/perception/pins` | `bowling_interfaces/PinRackState` (frame `lane`) | while the pins are in view | standing / down / unknown per slot |
| `/perception/ball` | `bowling_interfaces/BallState` (frame `lane`) | every camera frame | ball position, velocity, moving flag |
| `/perception/debug_image/compressed` | `sensor_msgs/CompressedImage` | every frame | overlay for humans only |

## Services (game logic calls)

| Service | Type | When |
|---|---|---|
| `/perception/capture_rack` | `bowling_interfaces/CaptureRack` | robot looks at the pins, before the kick |
| `/perception/count_fallen` | `bowling_interfaces/CountFallen` | after the ball stopped (`BallState.moving == false`), robot looks at the pins again |

## One frame of the game, seen from the game logic

1. Look at the pins (head search) -> wait for `/perception/pins.rack_locked`.
2. `capture_rack` -> reference "before".
3. Read `/perception/ball` + TF -> walk to the ball, kick.
4. Watch `/perception/ball` until `moving == false` (or timeout).
5. Look at the pins -> `count_fallen` -> score, `standing_ids` are the targets of throw 2.
6. Throw 2: repeat 3-5, then compare against the same "before" for the frame score.

## Pin numbering (seen from the robot)

```
 7   8   9  10      back
   4   5   6
     2   3
       1            front
```
