"""
Debounced perception of the person in front of the robot (Exercise 4, Step 2).

The detections flicker, so a single frame must not change what the behavior
believes. PersonMonitor turns the raw topics of the human_detector into
debounced conditions:

    present      a face or a body is seen               (person appears/leaves)
    body         the upper body is seen                 (stand up)
    raised_side  the robot arm(s) to wave, mirrored:     (wave / stop waving)
                 'left', 'right', 'both' or None

It only observes. Deciding what to do is the job of the state machine or
behavior tree.
"""

from rclpy.node import Node
from sensor_msgs.msg import RegionOfInterest
from std_msgs.msg import String

# Posture of the person -> robot arm(s) to wave. Mirror image: the right arm
# of the person is on the left side of the robot's view of them.
MIRRORED = {
    'left_arm_raised': 'right',
    'right_arm_raised': 'left',
    'both_arms_raised': 'both',
}


class Debounced:
    """
    A value that follows its raw input only after the input held long enough.

    A truthy new value (e.g. True, 'left') must hold for rise seconds, a
    falsy one (False, None) for fall seconds. Short flickers are ignored.
    """

    def __init__(self, rise: float, fall: float, initial=None) -> None:
        """Start at initial with the given delays in s."""
        self._rise = rise
        self._fall = fall
        self.value = initial
        self._candidate = initial
        self._since: float | None = None  # time the candidate appeared

    def update(self, raw, now: float) -> bool:
        """Feed the raw value at time now, return True if value changed."""
        if raw == self.value:
            self._since = None
            return False
        if raw != self._candidate or self._since is None:
            self._candidate = raw
            self._since = now
            return False
        delay = self._rise if raw else self._fall
        if now - self._since >= delay:
            self.value = raw
            self._since = None
            return True
        return False


class PersonMonitor:
    """Debounced presence, body and raised arm from the human_detector."""

    def __init__(self, node: Node, *,
                 face_timeout: float = 0.3,
                 appear_delay: float = 0.3, leave_delay: float = 1.5,
                 body_delay: float = 0.5,
                 raise_delay: float = 0.4, lower_delay: float = 0.8) -> None:
        """
        Subscribe to the face box and the posture of the human_detector.

        face_timeout: s without a face box until the face counts as unseen
        appear_delay / leave_delay: debounce of a person appearing / leaving
        body_delay: debounce of the upper body appearing and disappearing
        raise_delay / lower_delay: debounce of a raised / lowered arm
        """
        self._node = node
        self._face_timeout = face_timeout
        self._last_face = float('-inf')
        self._last_body = float('-inf')
        self._leave_delay = leave_delay
        self._posture = 'none'

        self._present = Debounced(appear_delay, leave_delay, False)
        self._body = Debounced(body_delay, body_delay, False)
        self._side = Debounced(raise_delay, lower_delay, None)

        node.create_subscription(
            RegionOfInterest, '/human_detector/face_box', self._on_face, 10)
        node.create_subscription(
            String, '/human_detector/posture', self._on_posture, 10)

    # ------------------------------------------------------------ conditions

    @property
    def present(self) -> bool:
        """Return True if a person (face or body) is there, debounced."""
        return self._present.value

    @property
    def body(self) -> bool:
        """Return True if the upper body of the person is seen, debounced."""
        return self._body.value

    @property
    def raised_side(self) -> str | None:
        """Return the mirrored robot arm(s) to wave, None if arms are down."""
        return self._side.value

    # -------------------------------------------------------------- updating

    def update(self, now: float) -> None:
        """Debounce the raw detections, call on every timer tick."""
        face = now - self._last_face < self._face_timeout
        body = self._posture != 'none'
        if body:
            self._last_body = now
            side = MIRRORED.get(self._posture)
        elif now - self._last_body < self._leave_delay:
            # No body: the arms are unknown, not down. Keep the last state,
            # so that a person leaving during a wave does not first trigger
            # the lowering. After leave_delay the person counts as gone.
            side = self._side.value
        else:
            side = None

        log = self._node.get_logger()
        if self._present.update(face or body, now):
            log.info(f'person {"appeared" if self.present else "left"}')
        if self._body.update(body, now):
            log.info(f'upper body {"seen" if self.body else "lost"}')
        if self._side.update(side, now):
            log.info(f'mirrored arm to wave: {self.raised_side}')

    def _on_face(self, box: RegionOfInterest) -> None:
        if box.width > 0 and box.height > 0:
            self._last_face = self._node.get_clock().now().nanoseconds * 1e-9

    def _on_posture(self, msg: String) -> None:
        self._posture = msg.data
