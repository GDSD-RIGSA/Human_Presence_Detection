"""What the B2 is doing (parked, moving, rotating, pivoting) and what that means for detection."""
import math
from collections import deque
from typing import NamedTuple, Optional

UNKNOWN, PARKED, MOVING, ROTATING, PIVOTING = 'UNKNOWN', 'PARKED', 'MOVING', 'ROTATING', 'PIVOTING'

PARK_SPEED = 0.05           # m/s: parked below this speed and PARK_YAW for PARK_DWELL_NS
PARK_YAW = 0.05             # rad/s
PARK_DWELL_NS = 1_000_000_000
MOVE_SPEED = 0.10           # m/s: at or above this the B2 is travelling
TURN_YAW = 0.10             # rad/s: at or above this the B2 is turning
# Once travelling or turning, the state is held down to the parked thresholds above.
SWITCH_NS = 600_000_000     # moving, rotating and pivoting change only after this long
STALE_NS = 500_000_000      # a motion sample older than this no longer describes the B2
SMOOTH_S = 0.25             # time constant of the velocity low-pass
POSE_WINDOW_NS = 600_000_000
POSE_MIN_SPAN_NS = 250_000_000
TITLES = {UNKNOWN: 'Motion unknown', PARKED: 'PARKED', MOVING: 'MOVING', ROTATING: 'ROTATING',
          PIVOTING: 'PIVOTING'}
COLORS = {UNKNOWN: '#8a96a3', PARKED: '#4cb782', MOVING: '#4aa3ff', ROTATING: '#f2a33a',
          PIVOTING: '#c28bff'}
HINT_STANDING = 'Standing people visible'
HINT_PARKED = 'Slow walkers detected after ~4 s; standing still people only if seen moving first'
HINT_MOVING = 'Moving people only; people who stand still are held 30 s'
HINT_UNKNOWN = 'No B2 velocity or odometry'
DIRECTIONS = ('forward', 'forward-left', 'left', 'backward-left', 'backward', 'backward-right',
              'right', 'forward-right')


class MotionReading(NamedTuple):
    state: str
    speed: float = 0.0       # m/s over the ground
    yaw_rate: float = 0.0    # rad/s, positive turns left
    vx: float = 0.0          # map frame
    vy: float = 0.0
    stopping: bool = False   # still held in a moving state, below the parked thresholds
    source: Optional[str] = None


class MotionTracker:
    """
    Classify B2 motion from /b2/base_velocity, else from the odometry pose.

    on_velocity takes a map-frame velocity, on_pose a map pose; stamps are nanoseconds on the
    clock update() is given. Samples are low-passed. The state changes with hysteresis: travelling
    from 0.10 m/s and turning from 0.10 rad/s hold until below 0.05, PARKED needs one second below
    0.05 m/s and 0.05 rad/s, and one moving state replaces another only after 0.6 s.
    """

    def __init__(self):
        self.poses = deque(maxlen=256)
        self.sample = None
        self.stamp = 0
        self.source = None
        self.updated_at = None
        self.clear()

    def clear(self):
        self.state = UNKNOWN
        self.translating = self.turning = False
        self.slow_since = None
        self.candidate, self.candidate_since = None, 0

    def on_velocity(self, stamp, vx, vy, yaw_rate):
        self._fold('velocity', stamp, (vx, vy, yaw_rate))

    def on_pose_lost(self):
        """Do not differentiate across a TF outage or keep displaying odometry-based motion."""
        self.poses.clear()
        if self.source == 'odometry':
            self.sample = self.source = None
            self.clear()

    def on_pose(self, stamp, x, y, yaw):
        poses = self.poses
        if poses and (stamp < poses[-1][0] or stamp - poses[-1][0] > STALE_NS):
            self.on_pose_lost()
        elif poses and stamp == poses[-1][0]:
            return
        poses.append((stamp, x, y, yaw))
        while stamp - poses[0][0] > POSE_WINDOW_NS:
            poses.popleft()
        first = poses[0]
        span = stamp - first[0]
        if span < POSE_MIN_SPAN_NS or (
                self.source == 'velocity' and abs(stamp - self.stamp) <= STALE_NS):
            return
        seconds = span / 1e9
        self._fold('odometry', stamp, ((x - first[1]) / seconds, (y - first[2]) / seconds,
                                       math.remainder(yaw - first[3], math.tau) / seconds))

    def _fold(self, source, stamp, velocity):
        dt = stamp - self.stamp
        if self.sample is not None:
            if dt < 0:
                return  # a delayed message must not replace more recent motion
            if dt > STALE_NS:
                self.clear()  # a new sample may arrive before update() observes the gap
        if self.sample is None or source != self.source or dt > STALE_NS:
            self.sample = velocity
        elif dt:
            alpha = 1 - math.exp(-dt / 1e9 / SMOOTH_S)
            self.sample = tuple(s + alpha * (v - s) for s, v in zip(self.sample, velocity))
        self.stamp, self.source = stamp, source

    def _enter(self, target, now):
        """Leaving UNKNOWN or PARKED is immediate; a moving state must hold to replace another."""
        if target == self.state:
            self.candidate = None
        elif self.state in (UNKNOWN, PARKED):
            self.state, self.candidate = target, None
        else:
            if self.candidate != target:
                self.candidate, self.candidate_since = target, now
            if now - self.candidate_since >= SWITCH_NS:
                self.state, self.candidate = target, None

    def update(self, now):
        """Classify at now (ns); call regularly, the parked dwell is measured between calls."""
        if self.updated_at is not None and not 0 <= now - self.updated_at <= STALE_NS:
            self.clear()
        self.updated_at = now
        if self.sample is None or abs(now - self.stamp) > STALE_NS:
            self.sample = self.source = None
            self.clear()
            return MotionReading(UNKNOWN)
        vx, vy, yaw_rate = self.sample
        speed, turn = math.hypot(vx, vy), abs(yaw_rate)
        self.translating = speed >= MOVE_SPEED or (self.translating and speed >= PARK_SPEED)
        self.turning = turn >= TURN_YAW or (self.turning and turn >= PARK_YAW)
        slow = speed < PARK_SPEED and turn < PARK_YAW
        if slow:
            self.candidate = None
            if self.slow_since is None:
                self.slow_since = now
            if now - self.slow_since >= PARK_DWELL_NS:
                self.state = PARKED
        else:
            self.slow_since = None
            if self.state == UNKNOWN and not (self.translating or self.turning):
                # first look at a B2 between the parked and the moving thresholds
                if speed / MOVE_SPEED >= turn / TURN_YAW:
                    self.translating = True
                else:
                    self.turning = True
            if self.translating or self.turning:
                self._enter(PIVOTING if self.translating and self.turning else
                            MOVING if self.translating else ROTATING, now)
            else:
                self.candidate = None
        stopping = slow and self.state not in (UNKNOWN, PARKED)
        if self.state == UNKNOWN:
            # slower than the parked thresholds, but not for a second yet
            return MotionReading(UNKNOWN, speed, yaw_rate, vx, vy, source=self.source)
        return MotionReading(self.state, speed, yaw_rate, vx, vy, stopping, self.source)


class MotionView(NamedTuple):
    """Everything the indicator shows, as text and numbers."""
    state: str
    title: str
    color: str
    speed_text: str
    direction_text: str
    hint: str
    heading: Optional[float]   # travel direction against the B2 nose, radians, left positive
    speed: float
    yaw_rate: float


def direction_name(heading):
    return DIRECTIONS[round(math.degrees(heading) / 45) % 8]


def describe(reading, yaw, clutter_removal_on):
    """
    Texts for a reading.

    yaw: B2 heading in the map frame, or None when the pose is unknown. clutter_removal_on:
    the radar's clutter removal is confirmed on (cloud tag 1).
    """
    state = reading.state
    if state == UNKNOWN and reading.source is None:
        return MotionView(UNKNOWN, TITLES[UNKNOWN], COLORS[UNKNOWN], '', '', HINT_UNKNOWN,
                          None, 0.0, 0.0)
    turn = math.degrees(reading.yaw_rate)
    side = 'left' if turn > 0 else 'right'
    speed_text = f'{reading.speed:.2f} m/s · {abs(turn):.0f} °/s'
    if abs(turn) >= 0.5:
        speed_text += f' {side}'
    heading = None
    travelling = state in (MOVING, PIVOTING) and reading.speed >= PARK_SPEED
    turning = state in (ROTATING, PIVOTING) and abs(reading.yaw_rate) >= PARK_YAW
    if travelling and yaw is not None:
        forward = reading.vx * math.cos(yaw) + reading.vy * math.sin(yaw)
        left = -reading.vx * math.sin(yaw) + reading.vy * math.cos(yaw)
        heading = math.atan2(left, forward)
    parts = []
    if state == PARKED:
        parts.append('stationary')
    elif state == UNKNOWN:
        parts.append('settling')
    elif reading.stopping:
        parts.append('stopping')
    else:
        if travelling:
            parts.append(direction_name(heading) if heading is not None else 'direction unknown')
        if turning:
            parts.append(f'turning {side}')
    if state == PARKED:
        hint = HINT_STANDING if clutter_removal_on else HINT_PARKED
    elif state == UNKNOWN:
        hint = ''
    else:
        hint = HINT_MOVING
    return MotionView(state, TITLES[state], COLORS[state], speed_text, ' · '.join(parts), hint,
                      heading, reading.speed, reading.yaw_rate)
