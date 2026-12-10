"""Head search for the pins: ROS-free state machine used by pin_search."""

import math

# Standing robot: start straight ahead and slightly down, then widen.
DEFAULT_SPOTS = [0.0, -0.35,
                 0.0, -0.6,
                 0.45, -0.35,
                 -0.45, -0.35,
                 0.45, -0.6,
                 -0.45, -0.6,
                 0.0, -0.1]


class SearchPlanner:
    """ROS-free state machine, so it can be tested without a robot.

    SEARCH -> TRACK when pins are seen, TRACK -> COUNT once the pins have
    stayed centred for `settle` s (or after `track_timeout` s), TRACK ->
    SEARCH when they are lost. COUNT holds the head still until restart():
    pins disappearing then means they were knocked over, not lost.

    update(now, pins_seen, head, centered) returns one of
      ('move', (pan, tilt), duration)  command the head
      ('track', None, 0)               enable the tracker (entering TRACK)
      ('search', None, 0)              disable the tracker (leaving TRACK)
      ('count', None, 0)               disable the tracker, hold the head (COUNT)
      None                             nothing to do
    """

    def __init__(self, spots, dwell=1.5, move_time=0.8, lost_timeout=1.0, confirm=0.3,
                 settle=0.6, track_timeout=4.0):
        self.spots = [tuple(s) for s in spots]
        self.dwell, self.move_time = dwell, move_time
        self.lost_timeout, self.confirm = lost_timeout, confirm
        self.state = 'SEARCH'
        self.index = -1
        self.next_move = 0.0          # when to go to the next spot
        self.settled = 0.0            # head has arrived (ignore images before)
        self.first_seen = None        # start of a run of "pins seen"
        self.last_seen = -math.inf
        self.settle, self.track_timeout = settle, track_timeout
        self.track_start = 0.0
        self.centered_since = None

    def restart(self, now=0.0):
        """Search again (e.g. after the robot moved)."""
        self.state = 'SEARCH'
        self.next_move = now
        self.first_seen = None

    def nearest_index(self, pan, tilt):
        return min(range(len(self.spots)),
                   key=lambda i: math.hypot(self.spots[i][0] - pan, self.spots[i][1] - tilt))

    def update(self, now, pins_seen, head=None, centered=False):
        if pins_seen:
            self.last_seen = now
            if self.first_seen is None:
                self.first_seen = now
        else:
            self.first_seen = None

        if self.state == 'SEARCH':
            # Pins seen for `confirm` s after the head settled -> track.
            if (self.first_seen is not None and now >= self.settled
                    and now - max(self.first_seen, self.settled) >= self.confirm):
                self.state = 'TRACK'
                self.track_start = now
                self.centered_since = None
                return ('track', None, 0)
            if now >= self.next_move:
                self.index = (self.index + 1) % len(self.spots)
                self.settled = now + self.move_time
                self.next_move = now + self.move_time + self.dwell
                return ('move', self.spots[self.index], self.move_time)
            return None

        if self.state == 'COUNT':
            return None

        # TRACK
        if pins_seen and centered:
            if self.centered_since is None:
                self.centered_since = now
        else:
            self.centered_since = None
        if ((self.centered_since is not None and now - self.centered_since >= self.settle)
                or now - self.track_start >= self.track_timeout):
            self.state = 'COUNT'
            return ('count', None, 0)
        if now - self.last_seen > self.lost_timeout:
            self.state = 'SEARCH'
            if head is not None:
                # continue with the spot after the one nearest to the head
                self.index = self.nearest_index(*head)
            self.next_move = now          # move right away
            self.first_seen = None
            return ('search', None, 0)
        return None
