# Perception interface (Group E, robot bowling)

The game logic (state machine / behavior tree) talks to perception **only**
through the topics, services and TF frames below. Everything else inside
perception may change without affecting the other modules.

## Frames (REP 103: x forward, y left, z up, metres)

| Frame | Origin | Published by |
|---|---|---|
| `lane` | On the table, in the middle of the lane at its beginning (start line). x points down the lane to the pins. Fixed. | `robot_localizer`, from marker 16 (placement measured once with `~/calibrate`) |
| `aruco_16` | Lane-start ArUco marker lying flat next to the start spot | `ainex_sensing/aruco_detector` |
| `world` | IMU-levelled frame at `base_link` (from `imu_orientation`) | perception: `lane -> world` from the marker (`robot_localizer`) |
| `base_footprint` | Floor point between the robot's ankles, x = robot heading | perception: `lane -> base_footprint` (`robot_localizer`) |
| `camera_optical_frame` | Robot camera | robot description |
| `rack` (optional) | Head-pin slot (pin 1) of the holder, x down the lane | static (holder is fixed), or a second marker |

Pin slot positions are fixed by the holder and stored in
`bowling_perception/config/rack_layout.yaml` (measured once in the `rack` frame).

## Topics (perception publishes)

| Topic | Type | Rate | Meaning |
|---|---|---|---|
| `/perception/robot_pose` | `geometry_msgs/PoseStamped` (frame `lane`) | 10 Hz | robot `base_footprint` in the lane; `header.stamp` = last marker sighting |
| `/perception/marker_visible` | `std_msgs/Bool` | 10 Hz | lane marker currently seen; the pose is held (only valid while standing still) when false |
| `/perception/pins` | `bowling_interfaces/PinRackState` (frame `lane`) | every camera frame | standing / down / unknown per slot, slot positions (`pin_detector`) |
| `/perception/ball` | `bowling_interfaces/BallState` (frame `lane`) | every camera frame | ball position, velocity, moving flag |
| `/perception/debug_image/compressed` | `sensor_msgs/CompressedImage` | every frame | overlay for humans only |

## Services (game logic calls)

| Service | Type | When |
|---|---|---|
| `/perception/capture_rack` | `bowling_interfaces/CaptureRack` | robot looks at the pins (~1 s), before the kick; `success=false` + reason if not ready yet: retry |
| `/perception/count_fallen` | `bowling_interfaces/CountFallen` | after the ball stopped (`BallState.moving == false`), robot looks at the pins again |

## Head (perception helper, `head_look_at`)

| Interface | Type | Meaning |
|---|---|---|
| `/perception/look_at_marker` | `std_srvs/Trigger` | turn the head to the lane-start marker (start pose if the lane pose is unknown) |
| `/perception/look_at_pins` | `std_srvs/Trigger` | turn the head to the pin holder (`pins_x`, `pins_y` in lane.yaml) |
| `/perception/look_at` | `geometry_msgs/PointStamped` (topic) | turn the head to any point, e.g. the ball |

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
