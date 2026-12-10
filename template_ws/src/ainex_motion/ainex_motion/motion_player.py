"""Non-blocking player for motions built from named postures."""

from ainex_motion.joint_commander import JointCommander


class MotionPlayer:
    """
    Plays motions, i.e. lists of (posture name, duration) steps.

    Each step sends its posture with set_positions(posture, duration), so the
    servos need exactly the duration of the step to reach it. The next step is
    sent when that duration has passed. The player never blocks: play() only
    stores the motion, and update() sends the postures that are due.
    """

    def __init__(self, commander: JointCommander, postures: dict) -> None:
        """Use commander to send the postures {posture: {joint: rad}}."""
        self._commander = commander
        self._postures: dict[str, dict[str, float]] = postures

        self._steps: list[tuple[str, float]] = []
        self._repeats_left: int | None = 0  # None: repeat until stop/play
        self._index = 0                     # next step to send
        self._deadline: float | None = None  # time when the sent step ends
        self._running = False

    def play(self, steps: list, repeat: int | None = 0) -> None:
        """
        Start the motion steps [(posture, duration)] and return at once.

        repeat is the number of repetitions after the first play, None
        repeats until stop() or a new play(). A running motion is replaced.
        Raises ValueError for unknown postures or invalid durations.
        """
        if not steps:
            raise ValueError('A motion needs at least one step')
        for posture, duration in steps:
            if posture not in self._postures:
                raise ValueError(f'Unknown posture: {posture}')
            if duration <= 0:
                raise ValueError(f'Duration of {posture} must be > 0')
        if repeat is not None and repeat < 0:
            raise ValueError('repeat must be >= 0 or None')

        self._steps = [(posture, float(duration)) for posture, duration in steps]
        self._repeats_left = repeat
        self._index = 0
        self._deadline = None  # the first step is sent on the next update()
        self._running = True

    def update(self, now: float) -> None:
        """Send the next posture if the previous step is over, now in s."""
        if not self._running:
            return
        if self._deadline is not None and now < self._deadline:
            return

        if self._index == len(self._steps):
            # The last step is over: next repetition or finished.
            if self._repeats_left is None or self._repeats_left > 0:
                if self._repeats_left is not None:
                    self._repeats_left -= 1
                self._index = 0
            else:
                self._running = False
                return

        posture, duration = self._steps[self._index]
        self._commander.set_positions(dict(self._postures[posture]), duration)
        self._deadline = now + duration
        self._index += 1

    def is_done(self) -> bool:
        """Return True if no motion is running (finished, stopped or none)."""
        return not self._running

    def stop(self) -> None:
        """Send no further posture, the joints stay at their last target."""
        self._running = False
