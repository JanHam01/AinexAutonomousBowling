# bowling_perception

Perception for the Group E robot bowling project. It works out where the robot
stands on the lane, where the ball is and whether it is rolling, and which pins
are still standing. Everything is reported in one fixed frame, `lane`.

The rest of the system (kick, walking, game logic) should only use the topics,
services and TF frames listed in
[`bowling_interfaces/INTERFACES.md`](../bowling_interfaces/INTERFACES.md).
Everything inside this package may change.

## Status (2026-12-17)

| Part | State | Output |
|---|---|---|
| Robot pose from the lane marker | works on robot 7 | TF `lane -> base_footprint`, `/perception/robot_pose` |
| Ball position + rolling detection | works; ball and pins can get confused (same orange) | `/perception/ball` |
| Head pointing (marker / pins / any point) | works | `/perception/look_at_*` |
| Pin states + count fallen | built, unreliable from the low camera (pins overlap) | `/perception/pins`, `/perception/capture_rack`, `/perception/count_fallen` |

Plan: the pins get repainted bright green. After that, re-tune the pin colors
(see [Tuning colors](#tuning-colors)), and ball and pins no longer get confused.

## Setup

Packages: `bowling_interfaces` (messages and services), `bowling_perception`
(this package) and `ainex_sensing` (its `aruco_detector` gained a `marker_ids`
filter). Python dependencies: OpenCV, NumPy and SciPy (already on the lab PCs).

```bash
cd ~/Desktop/AinexAutonomousBowling
colcon build --packages-select bowling_interfaces bowling_perception ainex_sensing
source setup_ws.sh --robot-id 7      # in EVERY terminal, also after each build
```

Without `source setup_ws.sh --robot-id 7` the terminal is on the wrong ROS
domain and sees no robot topics. `ros2 topic list` then shows only
`/parameter_events` and `/rosout`.

On the robot (over ssh), start the hardware and camera as usual:

```bash
./robot_launch.sh --robot-id 7
```

## Physical setup

- **Lane marker:** ArUco `DICT_4X4_50`, **ID 16**, black square **8 cm**, lying
  flat to the right of the lane start. Don't move it, otherwise recalibrate
  (see below). Other markers in the room are ignored.
- **`lane` frame:** origin in the middle of the lane at the start line, x down
  the lane towards the pins, y to the left, z up, in metres.
- **Pin holder:** its middle is 52 cm down the lane (`pins_x` in `config/lane.yaml`).
- **Ball:** radius 2.5 cm, strongly saturated orange.
- **Robot start:** anywhere behind the lane where the camera can see marker 16.

## Running

| Command | Starts |
|---|---|
| `ros2 launch bowling_perception localize_robot.launch.py` | robot model + RViz, joint states, IMU, ArUco detector, `robot_localizer` |
| `ros2 launch bowling_perception ball.launch.py` | the above + `head_look_at` + `ball_detector` (window with the ball circled) |
| `ros2 launch bowling_perception perception.launch.py` | the above + `pin_detector` (everything) |

Typical first check:

```bash
ros2 launch bowling_perception ball.launch.py
# second terminal (source setup_ws.sh --robot-id 7 first!)
ros2 service call /perception/look_at_marker std_srvs/srv/Trigger   # head to the marker
ros2 topic echo /perception/robot_pose                              # robot in the lane
ros2 topic echo /perception/ball                                    # ball in the lane
```

The log prints `robot in lane: x … y … yaw …` and the ball window shows
`ball x … y … v … m/s` and `MOVING` while it rolls.

### Using it from the kick / game code

```python
from bowling_interfaces.msg import BallState

def on_ball(msg: BallState):
    if msg.detected and not msg.moving:
        x, y = msg.position.x, msg.position.y      # ball centre in the lane frame [m]
```

The robot pose is on TF. Look up `lane -> base_footprint`, or get the ball
relative to the robot by transforming the ball point from `lane` into
`base_footprint` with `tf2`. To point the head at the ball, publish a
`geometry_msgs/PointStamped` (frame `lane`) on `/perception/look_at`.

The robot pose is only updated while marker 16 is visible **and within 12° of
the image centre**, because the lens distorts strongly at the edges.
`/perception/marker_visible` tells you whether it is. Between sightings the last
pose is held, so look at the marker again after walking.

## Calibration (only if the marker or the lane moved)

1. Put the robot on the lane centreline, facing the pins, with its feet a
   known distance before the start line. Enter that distance as `start_x` in
   `config/lane.yaml` (negative, e.g. `-0.28`).
2. Launch `localize_robot.launch.py`, call `/perception/look_at_marker`, and
   check that the marker is near the image centre.
3. `ros2 service call /robot_localizer/calibrate std_srvs/srv/Trigger`
4. Copy the printed `marker_x / marker_y / marker_yaw_deg` into
   `config/lane.yaml` and rebuild. The launch reads the **installed** copy, so
   edits in `src/` only take effect after `colcon build`.

## Tuning colors

```bash
ros2 run bowling_perception hsv_tuner
```

Click the object, adjust the sliders until only it is white in the mask, and
note the values. Ball colors go into `config/ball_detector.yaml` (`ball:`),
pin colors into `config/pin_detector.yaml` (`body:`). Then rebuild.

Current ball values: hue 0–7, plus 172–179 because red wraps around
(`h_wrap`), and saturation ≥ 150. For green pins, the pin hue will be around
40–80 and no longer overlaps the ball.

## How it works (code map)

| File | What |
|---|---|
| `robot_localizer.py` | Robot pose: marker 16 (PnP from `aruco_detector`) gives the camera pose relative to the table; only the head pan comes from the robot model. Publishes TF `lane -> world`, `lane -> base_footprint`. Service `~/calibrate`. |
| `lane_pose.py` | The 2D pose maths for the above, and `head_angles()` for pointing the head. No ROS. |
| `head_look_at.py` | Head services `/perception/look_at_marker`, `/perception/look_at_pins` and topic `/perception/look_at`. |
| `ball_vision.py` | Ball in one image: color mask → largest inscribed circle per blob → floor point at z = 2.5 cm → size check. `BallTracker`: median position at rest, velocity from a line fit, `moving` only after real travel. No ROS. |
| `ball_detector.py` | ROS node around `ball_vision`, publishes `/perception/ball` and an RViz marker. |
| `pin_vision.py`, `pipeline.py`, `rack.py`, `pin_detector_node.py` | Pin detection (blob mode and slot mode), rack layout and fallen-pin comparison. |
| `geometry.py` | Camera calibration, pixel ↔ floor projection. |
| `hsv_tuner.py` | Color tuning tool. |
| `pin_image_detector.py`, `pin_search.py`, `search_planner.py`, `image_rack.py` | Older image-only pin tools (no TF), kept for testing. |

Parameters are in `config/*.yaml`. Each file is commented.

## Tests

```bash
cd src/bowling_perception
python3 -m pytest -q test       # synthetic images, no robot or ROS needed
```

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `no images received`, no robot topics | `source setup_ws.sh --robot-id 7` missing in that terminal |
| Camera window freezes, `select() timeout` on the robot | Camera cable bent or loose (this was the cause on 2026-12-17). Fix the cable, then `pkill -f camera_pub` and restart `robot_launch.sh` |
| `Failed to open camera device 0` | Old camera process still running: `pkill -f camera_pub` |
| Robot pose off by a few cm or degrees | Marker near the image edge: call `look_at_marker` so it sits in the middle |
| Changed a yaml, nothing happens | Rebuild. The launch files use the installed copy |
| `ModuleNotFoundError` after copying files | A file is missing or misnamed in `bowling_perception/bowling_perception/`. Rebuild and check `install/…/site-packages/bowling_perception/` |
| Ball flagged MOVING at rest | Increase `min_travel` in `ball_detector.yaml` |
| Pins detected as the ball | Lower `h_high` or raise `s_low` for the ball (or repaint the pins) |
