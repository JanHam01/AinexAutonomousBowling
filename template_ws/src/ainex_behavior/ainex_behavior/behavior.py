"""
Interactive behavior of Exercise 4: a state machine in plain Python.

    SITTING_DOWN --done--> SEATED --body seen--> STANDING_UP --done--> STANDING
          ^                                                         |      ^
          |                                                 arm raised   arms down
          |                                                         v      |
          +--------- person left (any state above SEATED) ------ WAVING -> LOWERING

Every 20 ms the timer
  1. updates the debounced perception and the motion blocks,
  2. applies the global rule: the person left while the robot is up ->
     stop waving at once and sit down,
  3. runs the transition of the current state,
  4. switches the tracking: on while a person is present (except while
     sitting down), and centers the head shortly after it was switched off.

The tracking is not a state: it only depends on the presence of the person,
so it runs next to the state machine. The building blocks (Body, Wave, Head,
TrackingSwitch, PersonMonitor) are in skills.py and perception.py.
"""

from enum import Enum

from ainex_behavior.perception import PersonMonitor
from ainex_behavior.skills import Body, Head, SLOW, TrackingSwitch, Wave, load_postures
from ainex_motion.joint_commander import JointCommander
from ainex_motion.motion_player import MotionPlayer
import rclpy
from rclpy.node import Node

CENTER_DELAY = 0.5  # s, let the tracker stop before the head is centered
CENTER_DURATION = 2.0  # s, the head position is unknown to this node


class State(Enum):
    """States of the behavior."""

    SITTING_DOWN = 'sitting down'
    SEATED = 'seated'
    STANDING_UP = 'standing up'
    STANDING = 'standing'
    WAVING = 'waving'
    LOWERING = 'lowering'


# States in which the robot is up (standing or getting up) and must sit
# down when the person leaves.
UP = (State.STANDING_UP, State.STANDING, State.WAVING, State.LOWERING)


class Behavior(Node):
    """Owns the body and the arms, switches the target tracker."""

    def __init__(self) -> None:
        """Create the blocks, the parameters and the timer."""
        super().__init__('behavior')
        p = self.declare_parameter
        # Debounce times in s, see PersonMonitor.
        self.person = PersonMonitor(
            self,
            face_timeout=p('face_timeout', 0.3).value,
            appear_delay=p('appear_delay', 0.3).value,
            leave_delay=p('leave_delay', 1.5).value,
            body_delay=p('body_delay', 0.5).value,
            raise_delay=p('raise_delay', 0.4).value,
            lower_delay=p('lower_delay', 0.8).value,
        )
        # Unlock legs and arms while seated and waiting, against heating.
        self._unlock_seated = p('unlock_when_seated', False).value

        commander = JointCommander(self)
        player = MotionPlayer(commander, load_postures())
        self.body = Body(self, commander, player)
        self.wave = Wave(self, player)
        self.head = Head(commander)
        self.tracking = TrackingSwitch(self)

        self.state: State | None = None  # None until the robot is there
        self._center_at: float | None = None  # time to center the head
        self.create_timer(0.02, self._on_timer)  # 50 Hz

    # ---------------------------------------------------------------- helpers

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _set_state(self, state: State) -> None:
        if state != self.state:
            old = self.state.value if self.state else 'start'
            self.get_logger().info(f'[{old}] -> [{state.value}]')
            self.state = state

    def _robot_ready(self) -> bool:
        """Return True if /motor_interface subscribes, else messages get lost."""
        return (self.count_subscribers('/set_joint_positions') > 0
                and self.count_subscribers('/lock_joint') > 0)

    # ------------------------------------------------------------------ timer

    def _on_timer(self) -> None:
        now = self._now()
        if self.state is None:
            if not self._robot_ready():
                self.get_logger().info(
                    'Waiting for /motor_interface...', throttle_duration_sec=2.0)
                return
            # Start: positions unknown, so sit down and center the head slowly.
            self.body.sit(SLOW)
            self.head.center(SLOW)
            self._set_state(State.SITTING_DOWN)

        # 1. perception and motion blocks
        self.person.update(now)
        self.body.update(now)
        self.wave.update()

        # 2. global rule: the person left while the robot is up
        if self.state in UP and not self.person.present:
            self.get_logger().info('Person left: stop waving, sit down')
            self.wave.abort()
            self.body.sit()
            self._set_state(State.SITTING_DOWN)

        # 3. transitions of the current state
        self._step()

        # 4. tracking next to the state machine
        self._update_tracking(now)

    def _step(self) -> None:
        state = self.state
        if state == State.SITTING_DOWN:
            if self.body.is_done() and self.body.posture == 'seated':
                self._set_state(State.SEATED)
                if self._unlock_seated:
                    self.body.unlock()

        elif state == State.SEATED:
            if self.person.present and self.person.body:
                self.body.stand()
                self._set_state(State.STANDING_UP)

        elif state == State.STANDING_UP:
            # A lost face does not matter here, the tracker holds the head.
            if self.body.is_done():
                self._set_state(State.STANDING)

        elif state == State.STANDING:
            side = self.person.raised_side
            if side is not None:
                self.get_logger().info(f'Arm raised: waving {side} (mirrored)')
                self.wave.start(side)
                self._set_state(State.WAVING)

        elif state == State.WAVING:
            # The side is fixed in Wave, a second arm going up does not
            # change it. Only all arms down ends the wave.
            if self.person.raised_side is None:
                self.wave.lower()
                self._set_state(State.LOWERING)

        elif state == State.LOWERING:
            if not self.wave.running:
                self._set_state(State.STANDING)

    def _update_tracking(self, now: float) -> None:
        was_on = self.tracking.enabled
        on = self.person.present and self.state != State.SITTING_DOWN
        self.tracking.set_enabled(on)
        self.tracking.update(now)

        if was_on and not on:
            self._center_at = now + CENTER_DELAY  # after the tracker stopped
        elif on:
            self._center_at = None  # the tracker owns the head again
        if self._center_at is not None and now >= self._center_at:
            self.head.center(CENTER_DURATION)
            self._center_at = None


def main(args=None) -> None:
    """Run the behavior until Ctrl+C."""
    rclpy.init(args=args)
    node = Behavior()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
