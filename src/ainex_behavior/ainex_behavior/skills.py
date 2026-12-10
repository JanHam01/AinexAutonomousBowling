"""
Building blocks of the behavior (Exercise 4, Step 2).

Each block does one thing and never blocks. They are combined later by the
state machine or behavior tree, which decides when to call what.

    Body            sit / stand / unlock the body (legs and arms)
    Wave            raise the arm(s), wave until told to stop, lower or abort
    Head            center the head while the tracker is off
    TrackingSwitch  switch the target_tracker on and off

Body and Wave share one MotionPlayer, so that the body and the arms have a
single source of commands. The owner calls Body.update(now) and
Wave.update() on every timer tick.
"""

import os

from ainex_motion.joint_commander import JointCommander
from ainex_motion.motion_player import MotionPlayer
from ainex_skills.wave_demo import WAVES
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from std_msgs.msg import Bool
import yaml

LEGS = [f'{s}_{j}' for s in ('l', 'r')
        for j in ('hip_yaw', 'hip_roll', 'hip_pitch', 'knee', 'ank_pitch', 'ank_roll')]
ARMS = [f'{s}_{j}' for s in ('l', 'r')
        for j in ('sho_pitch', 'sho_roll', 'el_pitch', 'el_yaw')]
BODY = LEGS + ARMS
HEAD = ['head_pan', 'head_tilt']

SLOW = 3.0   # s, first move from an unknown position (rule 3 of Section 2)
STAND = 2.5  # s, stand-up (2 to 3 s in the sheet)
SIT = 3.0    # s, sit-down


def load_postures() -> dict:
    """Load {posture: {joint: rad}} from config/postures.yaml of ainex_motion."""
    path = os.path.join(get_package_share_directory('ainex_motion'),
                        'config', 'postures.yaml')
    with open(path, 'r') as f:
        return yaml.safe_load(f)


class Body:
    """Sit and stand with the legs and arms, never the head."""

    def __init__(self, node: Node, commander: JointCommander,
                 player: MotionPlayer) -> None:
        """Use the shared commander and player of the behavior node."""
        self._node = node
        self._commander = commander
        self._player = player
        self.posture = 'unknown'   # 'seated', 'standing', 'unknown'
        self._target = 'unknown'   # posture of the running motion

    def sit(self, duration: float = SIT) -> None:
        """Lock the body and sit down within duration."""
        self._go('seated', duration)

    def stand(self, duration: float = STAND) -> None:
        """Lock the body and stand up within duration (head not included)."""
        self._go('stand', duration)

    def is_done(self) -> bool:
        """Return True if the last sit or stand has finished."""
        return self._player.is_done()

    def unlock(self) -> bool:
        """Unlock the body, only when seated. Return True if unlocked."""
        if self.posture != 'seated' or not self._player.is_done():
            self._node.get_logger().warn('Refusing to unlock: robot is not seated')
            return False
        self._commander.unlock(BODY)
        self._node.get_logger().info('Body unlocked (seated)')
        return True

    def update(self, now: float) -> None:
        """Advance the shared player, call on every timer tick."""
        self._player.update(now)
        if self._player.is_done() and self._target != 'unknown':
            self.posture = self._target
            self._target = 'unknown'

    def _go(self, posture: str, duration: float) -> None:
        self._commander.lock(BODY)
        self._player.play([(posture, duration)])
        self.posture = 'unknown'  # moving
        self._target = 'seated' if posture == 'seated' else 'standing'
        self._node.get_logger().info(f'Body -> {posture} in {duration} s')


class Wave:
    """
    The wave of Exercise 3: raise, wave cycles until lower(), lower.

    The side ('left', 'right', 'both') is fixed when the wave starts, so a
    second arm going up during a wave does not change it.
    """

    def __init__(self, node: Node, player: MotionPlayer) -> None:
        """Use the shared player of the behavior node."""
        self._node = node
        self._player = player
        self.side: str | None = None
        self.phase = 'idle'  # 'idle', 'raise', 'cycle', 'lower'

    def start(self, side: str) -> None:
        """Raise the arm(s) of side and keep waving."""
        if side not in WAVES:
            raise ValueError(f'Unknown wave side: {side}')
        self.side = side
        self.phase = 'raise'
        self._player.play(WAVES[side]['raise'])
        self._node.get_logger().info(f'Wave {side}: raise')

    def lower(self) -> None:
        """Stop waving and lower the arm(s) to stand."""
        if self.phase in ('raise', 'cycle'):
            self.phase = 'lower'
            self._player.play(WAVES[self.side]['lower'])
            self._node.get_logger().info(f'Wave {self.side}: lower')

    def abort(self) -> None:
        """Stop at once, no lowering (e.g. the person left, the robot sits)."""
        if self.phase != 'idle':
            self._player.stop()
            self._node.get_logger().info(f'Wave {self.side}: aborted')
        self.phase = 'idle'
        self.side = None

    @property
    def running(self) -> bool:
        """Return True while raising, waving or lowering."""
        return self.phase != 'idle'

    def update(self) -> None:
        """Move to the next phase, call on every tick after Body.update."""
        if not self._player.is_done():
            return
        if self.phase == 'raise':
            self.phase = 'cycle'
            self._player.play(WAVES[self.side]['cycle'], repeat=None)
            self._node.get_logger().info(f'Wave {self.side}: waving')
        elif self.phase == 'lower':
            self._node.get_logger().info(f'Wave {self.side}: done')
            self.phase = 'idle'
            self.side = None


class Head:
    """Commands the head, only while the target tracker is off."""

    def __init__(self, commander: JointCommander) -> None:
        """Use the shared commander of the behavior node."""
        self._commander = commander

    def center(self, duration: float = SLOW) -> None:
        """Lock the head and move both head joints to 0."""
        self._commander.lock(HEAD)
        self._commander.set_positions({'head_pan': 0.0, 'head_tilt': 0.0}, duration)


class TrackingSwitch:
    """Switches the target_tracker on and off via /target_tracker/enable."""

    RESEND = 1.0  # s, repeat the state in case the tracker started later

    def __init__(self, node: Node) -> None:
        """Create the publisher, tracking starts switched off."""
        self._node = node
        self._pub = node.create_publisher(Bool, '/target_tracker/enable', 10)
        self.enabled = False
        self._last_sent = float('-inf')

    def set_enabled(self, enabled: bool) -> None:
        """Switch the tracking on or off."""
        if enabled != self.enabled:
            self.enabled = enabled
            self._last_sent = float('-inf')  # send on the next update
            self._node.get_logger().info(f'Tracking {"on" if enabled else "off"}')

    def update(self, now: float) -> None:
        """Publish the state when it changed and once per RESEND."""
        if now - self._last_sent >= self.RESEND:
            self._pub.publish(Bool(data=self.enabled))
            self._last_sent = now
