"""
Fall recovery of Tutorial 6, Exercise 4, Step 2: a state machine in plain Python.

    STARTUP --robot there--> STANDING_UP --done--> MONITOR
                                                    |    ^
                    fallen_forward / fallen_backward |    | cooldown over
                    (debounced)                      v    |
                                               RECOVERING -> COOLDOWN

    fallen_forward  -> lie_to_stand      (face down)
    fallen_backward -> recline_to_stand  (face up)
    fallen_left / fallen_right: no motion, report and wait in MONITOR until
                                the robot lies on its front or back.

Every 20 ms the timer debounces /fall_state of the fall detector of
Tutorial 2, advances the MotionPlayer and runs the transition of the current
state. The walking node must not run at the same time (rule 1).
"""

from enum import Enum
import os

from ainex_behavior.perception import Debounced
from ainex_behavior.skills import BODY, load_postures, SLOW
from ainex_motion.joint_commander import JointCommander
from ainex_motion.motion_player import MotionPlayer
from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import yaml

# Fall states of the fall detector of Tutorial 2 -> recovery motion.
# Adjust the strings if your detector uses other ones.
RECOVERY_MOTION = {
    'fallen_forward': 'lie_to_stand',
    'fallen_backward': 'recline_to_stand',
}
SIDE_FALLS = ('fallen_left', 'fallen_right')


class State(Enum):
    """States of the fall recovery."""

    STARTUP = 'startup'
    STANDING_UP = 'standing up'
    MONITOR = 'monitor'
    RECOVERING = 'recovering'
    COOLDOWN = 'cooldown'


def load_recovery(postures: dict) -> dict:
    """
    Add the keyframes of fall_recovery.yaml of ainex_motion to postures.

    Returns the motions {motion: [(posture, duration)]} for MotionPlayer.play().
    """
    path = os.path.join(get_package_share_directory('ainex_motion'),
                        'config', 'fall_recovery.yaml')
    with open(path, 'r') as f:
        data = yaml.safe_load(f)
    postures.update(data['postures'])
    return {name: [tuple(step) for step in steps]
            for name, steps in data['motions'].items()}


class FallRecovery(Node):
    """Owns the body joints, plays the recovery motion that matches /fall_state."""

    def __init__(self) -> None:
        """Create the parameters, the player, the subscription and the timer."""
        super().__init__('fall_recovery_node')
        p = self.declare_parameter
        # imu_orientation already confirms a fall after it held 1 s and
        # publishes /fall_state only on changes. settle_time is extra time to
        # let the robot lie still, and the wait before a retry.
        self._settle_time = p('settle_time', 0.5).value
        # After a recovery the IMU filter needs a moment to report upright.
        self._cooldown = p('cooldown', 1.0).value
        # Hiwonder's last keyframe has bent knees: move to our stand afterwards.
        self._stand_after = p('stand_after', 1.0).value
        self._max_attempts = p('max_attempts', 3).value

        postures = load_postures()
        self._motions = load_recovery(postures)
        for motion in RECOVERY_MOTION.values():
            if motion not in self._motions:
                raise ValueError(f'{motion} missing in fall_recovery.yaml')
        self._commander = JointCommander(self)
        self._player = MotionPlayer(self._commander, postures)

        # Last /fall_state: 'stand', 'fallen_forward', ... It is published
        # only on changes, so it stays valid until the next message.
        self._raw: str | None = None
        self._fall = Debounced(self._settle_time, self._settle_time, None)
        self._reported: str | None = None     # side fall already reported
        self._attempts = 0                    # recoveries since last upright
        self._cooldown_end = 0.0

        self.state = State.STARTUP
        self.create_subscription(String, '/fall_state', self._on_fall_state, 10)
        self.create_timer(0.02, self._on_timer)  # 50 Hz, the steps are 0.2-0.5 s

    # ---------------------------------------------------------------- helpers

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _set_state(self, state: State) -> None:
        if state != self.state:
            self.get_logger().info(f'[{self.state.value}] -> [{state.value}]')
            self.state = state

    def _robot_ready(self) -> bool:
        """Return True if /motor_interface subscribes, else messages get lost."""
        return (self.count_subscribers('/set_joint_positions') > 0
                and self.count_subscribers('/lock_joint') > 0)

    def _on_fall_state(self, msg: String) -> None:
        self._raw = msg.data

    def _update_fall(self, now: float) -> None:
        """Debounce /fall_state, the last received state holds until the next."""
        if self._raw is None:
            self.get_logger().info('Waiting for /fall_state (imu_orientation)...',
                                   throttle_duration_sec=5.0)
        if self._fall.update(self._raw, now):
            self.get_logger().info(f'fall state: {self._fall.value}')

    # ------------------------------------------------------------------ timer

    def _on_timer(self) -> None:
        now = self._now()
        if self.state == State.STARTUP:
            if not self._robot_ready():
                self.get_logger().info(
                    'Waiting for /motor_interface...', throttle_duration_sec=2.0)
                return
            # Positions unknown: lock the body and stand up slowly.
            self._commander.lock(BODY)
            self._player.play([('stand', SLOW)])
            self._set_state(State.STANDING_UP)

        self._update_fall(now)
        self._player.update(now)
        self._step(now)

    def _step(self, now: float) -> None:
        state = self.state
        if state == State.STANDING_UP:
            if self._player.is_done():
                self._set_state(State.MONITOR)

        elif state == State.MONITOR:
            self._monitor()

        elif state == State.RECOVERING:
            if self._player.is_done():
                self._cooldown_end = now + self._cooldown
                self._set_state(State.COOLDOWN)

        elif state == State.COOLDOWN:
            if now >= self._cooldown_end:
                # The fall state from before the motion is outdated: it has to
                # hold settle_time again, so a failed recovery is retried only
                # once the robot lies still.
                self._fall = Debounced(self._settle_time, self._settle_time, None)
                self._set_state(State.MONITOR)

    def _monitor(self) -> None:
        """Start the matching recovery motion for a debounced fall state."""
        fall = self._fall.value
        if fall is None:
            return

        if fall in RECOVERY_MOTION:
            if self._attempts >= self._max_attempts:
                self.get_logger().error(
                    f'Still {fall} after {self._attempts} recoveries, giving up. '
                    'Put the robot upright by hand.', throttle_duration_sec=5.0)
                return
            motion = RECOVERY_MOTION[fall]
            self._attempts += 1
            self._reported = None
            self.get_logger().info(f'{fall}: {motion} (attempt {self._attempts})')
            self._commander.lock(BODY)
            self._player.play(self._motions[motion] + [('stand', self._stand_after)])
            self._player.update(self._now())  # send the first keyframe right away
            self._set_state(State.RECOVERING)

        elif fall in SIDE_FALLS:
            if self._reported != fall:
                self.get_logger().warn(f'{fall}: no recovery motion, waiting until '
                                       'the robot lies on its front or back')
                self._reported = fall

        else:
            # Upright, or any other non-fall state of your detector.
            if self._attempts > 0:
                self.get_logger().info(f'Upright again ({fall})')
            self._attempts = 0
            self._reported = None


def main(args=None) -> None:
    """Run the fall recovery until Ctrl+C."""
    rclpy.init(args=args)
    node = FallRecovery()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()