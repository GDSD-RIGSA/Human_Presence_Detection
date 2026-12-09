"""The scripted alpha scenario (map frame, metres): three people walk around the building.

With robot:=unitree the B2 (unitree_mujoco) stands guard at SENTRY_POST. With robot:=scripted
it patrols the hallway instead (or, with patrol:=false, stands still at SENTRY_POST). Only the
simulation nodes use this file. The detector never sees it; the evaluator uses the people's
positions (published as ground truth on /sim/people) to score the detections.
"""
import math

SCENARIO_S = 80.0      # the scene repeats every 80 s
PATROL_SPEED = 0.35    # m/s, B2
TURN_S = 4.0           # s, the scripted B2 turns on the spot at each end of the patrol
PATROL = [(-10.0, -0.8), (10.0, -0.8)]   # robot:=scripted, back and forth along the hallway
PATROL_SEGMENTS = 10         # 2 m between scan stops on each leg of the hallway
SETTLE_S = 0.5
SCAN_S = 3.0
# Placeholder based on the LiDAR position in Unitree's B2 MJCF, not a measured bracket.
TOP_RADAR_XYZ = (0.34218, 0.0, 0.31)
ROUTE_WAYPOINTS = ((0.0, 0.0, math.pi / 2), (0.0, 4.0, math.pi / 2),
                   (-2.0, 4.0, math.pi))
ROUTE_PEOPLE = ((0.7, 7.0, 0.0), (-5.0, 3.3, 0.0))
WAYPOINT_LEGS = tuple(
    (before, stop, math.dist(before[:2], stop[:2]) / PATROL_SPEED,
     TURN_S if before[2] != stop[2] else 0.0)
    for before, stop in zip(ROUTE_WAYPOINTS, ROUTE_WAYPOINTS[1:]))
SCAN_NS = round(SCAN_S * 1e9)
REQUEST_MAX_AGE_NS = 500_000_000
PARKED_LEASE_NS = 350_000_000
PARKED_REFRESH_NS = 100_000_000
# robot:=unitree: where the unitree_mujoco world origin sits in the map (x, y, yaw);
# robot:=scripted patrol:=false: where the scripted B2 stands
SENTRY_POST = (-2.0, 0.0, 0.0)
WALK = 0.8             # m/s, people

PEOPLE = [
    # leaves the meeting room and walks to the entrance
    dict(start=4.0, path=[(-1.2, 5.0), (0.8, 3.2), (0.8, 2.0), (3.0, 0.8), (13.5, 0.4)]),
    # comes out of the workshop, walks down the hallway into the office
    dict(start=18.0, path=[(8.6, -6.4), (6.4, -4.6), (5.5, -2.5), (4.0, -1.0), (2.0, 1.6),
                           (-9.4, 1.6), (-9.4, 2.6), (-10.5, 5.0)]),
    # comes in through the entrance and goes into the workshop
    dict(start=48.0, path=[(13.5, -0.5), (7.0, -0.6), (5.5, -1.5), (5.5, -4.0), (3.0, -6.0)]),
]


def along(path, dist):
    """
    (x, y, heading) at distance `dist` along a polyline.

    None before its start / after its end.
    """
    if dist < 0:
        return None
    for (x1, y1), (x2, y2) in zip(path, path[1:]):
        seg = math.hypot(x2 - x1, y2 - y1)
        if dist <= seg:
            t = dist / seg
            return x1 + (x2 - x1) * t, y1 + (y2 - y1) * t, math.atan2(y2 - y1, x2 - x1)
        dist -= seg
    return None


def robot_pose(t):
    """B2 pose (x, y, yaw) at time t (s since start); the patrol does not reset with the scene.
    Walks from PATROL[0] to PATROL[1], turns on the spot, walks back, turns, and so on."""
    (x1, y1), (x2, y2) = PATROL
    walk = math.hypot(x2 - x1, y2 - y1) / PATROL_SPEED
    yaw = math.atan2(y2 - y1, x2 - x1)
    d = t % (2 * (walk + TURN_S))
    legs = (((x1, y1), (x2, y2), yaw), ((x2, y2), (x1, y1), yaw + math.pi))
    for (ax, ay), (bx, by), heading in legs:
        if d < walk:
            f = d / walk
            return ax + (bx - ax) * f, ay + (by - ay) * f, heading
        d -= walk
        if d < TURN_S:
            return bx, by, heading + math.pi * d / TURN_S
        d -= TURN_S


def stop_scan_pose(t):
    """Return (pose, phase); freeze the patrol clock during each settle and scan window."""
    walk = math.dist(*PATROL) / PATROL_SPEED
    leg = walk / PATROL_SEGMENTS
    interval = leg + SETTLE_S + SCAN_S
    leg_duration = PATROL_SEGMENTS * interval
    cycle = leg_duration + TURN_S
    elapsed = t % (2 * cycle)
    returning = elapsed >= cycle
    elapsed -= cycle if returning else 0.0
    offset = walk + TURN_S if returning else 0.0
    if elapsed >= leg_duration:
        return robot_pose(offset + walk + elapsed - leg_duration), 'turning'
    segment, within = divmod(elapsed, interval)
    pose = robot_pose(offset + segment * leg + min(within, leg))
    if within < leg:
        return pose, 'moving'
    return pose, 'settling' if within < leg + SETTLE_S else 'scanning'


def waypoint_pose(t):
    """One-shot L route; return the simulated pose and current movement/scan phase."""
    for before, stop, walk, turn in WAYPOINT_LEGS:
        x, y, yaw = before
        sx, sy, heading = stop
        if turn:
            if t < turn:
                return (x, y, yaw + (heading - yaw) * t / turn), 'turning'
            t -= turn
        if t < walk:
            f = t / walk
            return (x + (sx - x) * f, y + (sy - y) * f, heading), 'moving'
        t -= walk
        if t < SETTLE_S:
            return stop, 'settling'
        t -= SETTLE_S
        if t < SCAN_S:
            return stop, 'scanning'
        t -= SCAN_S
    return ROUTE_WAYPOINTS[-1], 'finished'


ARENA_X, ARENA_Y = 20.0, 16.0
ARENA_PEOPLE = ((6.0, 1.0, 0.0), (12.0, -6.0, 0.0), (-8.0, 9.0, 0.0),
                (-14.0, -8.0, 0.0))
ARENA_WALLS = ((-ARENA_X, -ARENA_Y, ARENA_X, -ARENA_Y),
               (ARENA_X, -ARENA_Y, ARENA_X, ARENA_Y),
               (ARENA_X, ARENA_Y, -ARENA_X, ARENA_Y),
               (-ARENA_X, ARENA_Y, -ARENA_X, -ARENA_Y),
               (7.0, -3.0, 7.0, -0.5))
DRIVE_TIMEOUT_NS = 250_000_000
# MuJoCo radar intensity model only; not calibrated for the TI hardware.
SIM_PERSON_SNR_DB = 13.0


class ScanSession:
    def __init__(self):
        self.scan_ns = self.scan_end_ns = None
        self.parked = self.stopping = False

    def start(self, now_ns, parked):
        self.scan_ns = now_ns
        self.scan_end_ns = now_ns + (PARKED_LEASE_NS if parked else SCAN_NS)
        self.parked, self.stopping = parked, False

    def active_phase(self, now_ns):
        if self.scan_ns is None:
            return None
        if self.parked and self.scan_end_ns - now_ns <= PARKED_LEASE_NS - PARKED_REFRESH_NS:
            self.scan_end_ns = now_ns + PARKED_LEASE_NS
        if now_ns < self.scan_end_ns:
            return 'parked_scan' if self.parked else (
                'stopping_scan' if self.stopping else 'scanning')
        return None

    def stop(self, request_ns, now_ns):
        if (self.parked and request_ns >= self.scan_ns
                and 0 <= now_ns - request_ns <= REQUEST_MAX_AGE_NS):
            # Hold until all already published radar permissions expire.
            self.parked, self.stopping = False, True


class FreeDrive(ScanSession):
    """Kinematic arena; a fresh command drives only when no scan holds the robot."""

    def __init__(self, epoch_ns):
        super().__init__()
        self.x = self.y = self.yaw = 0.0
        self.last_ns = self.settle_since = epoch_ns
        self.command_ns = None
        self.linear = self.angular = 0.0
        self.ready_ns = None

    def drive(self, stamp, now, linear, angular):
        if (not 0 <= now - stamp < DRIVE_TIMEOUT_NS
                or (self.command_ns is not None and stamp <= self.command_ns)):
            return
        self.command_ns = stamp
        if not all(math.isfinite(v) for v in (linear, angular)):
            linear = angular = 0.0
        if self.scan_ns is not None:
            linear = angular = 0.0
        self.linear = max(-1.0, min(1.0, linear))
        self.angular = max(-1.0, min(1.0, angular))

    def pose(self, now):
        dt = max(0.0, min(0.1, (now - self.last_ns) * 1e-9))
        self.last_ns = now
        phase = self.active_phase(now)
        if phase is None:
            self.scan_ns = self.scan_end_ns = None
            fresh = self.command_ns is not None and 0 <= now - self.command_ns < DRIVE_TIMEOUT_NS
            if fresh and (self.linear or self.angular):
                yaw = self.yaw + self.angular * dt / 2
                self.x = max(1 - ARENA_X, min(ARENA_X - 1,
                                              self.x + self.linear * dt * math.cos(yaw)))
                self.y = max(1 - ARENA_Y, min(ARENA_Y - 1,
                                              self.y + self.linear * dt * math.sin(yaw)))
                self.yaw = math.remainder(self.yaw + self.angular * dt, math.tau)
                self.settle_since = now
                self.ready_ns = None
                phase = 'moving' if self.linear else 'turning'
            elif now - self.settle_since < round(SETTLE_S * 1e9):
                phase = 'settling'
            else:
                if self.ready_ns is None:
                    self.ready_ns = now
                phase = 'ready'
        return (self.x, self.y, self.yaw), phase

    def request(self, request_ns, now_ns, parked=False):
        if (self.ready_ns is None or request_ns < self.ready_ns
                or not 0 <= now_ns - request_ns <= REQUEST_MAX_AGE_NS
                or (self.command_ns is not None and now_ns - self.command_ns < DRIVE_TIMEOUT_NS
                    and (self.linear or self.angular))):
            return False
        self.ready_ns = None
        self.linear = self.angular = 0.0
        self.start(now_ns, parked)
        return True


class ManualWaypointRoute(ScanSession):
    """Pause the route clock after settling until a fresh operator request is accepted."""

    def __init__(self, epoch_ns):
        super().__init__()
        self.epoch_ns = epoch_ns
        self.index = 0
        self.pause_ns = 0
        self.ready_ns = None
        self.scan_starts = []
        elapsed = 0.0
        for _, _, walk, turn in WAYPOINT_LEGS:
            elapsed += walk + turn + SETTLE_S
            self.scan_starts.append(round(elapsed * 1e9))
            elapsed += SCAN_S

    def pose(self, now_ns):
        phase = self.active_phase(now_ns)
        if phase is not None:
            return ROUTE_WAYPOINTS[self.index], phase
        if self.scan_ns is not None:
            self.pause_ns += self.scan_end_ns - self.scan_ns - SCAN_NS
            self.scan_ns = self.scan_end_ns = None
        elapsed = now_ns - self.epoch_ns - self.pause_ns
        if self.index < len(self.scan_starts) and elapsed >= self.scan_starts[self.index]:
            if self.ready_ns is None:
                self.ready_ns = now_ns
            return ROUTE_WAYPOINTS[self.index + 1], 'ready'
        return waypoint_pose(max(0.0, elapsed * 1e-9))

    def request(self, request_ns, now_ns, parked=False):
        if (self.ready_ns is None or request_ns < self.ready_ns
                or not 0 <= now_ns - request_ns <= REQUEST_MAX_AGE_NS):
            return False
        self.pause_ns = now_ns - self.epoch_ns - self.scan_starts[self.index]
        self.start(now_ns, parked)
        self.index += 1
        self.ready_ns = None
        return True


def people_poses(t):
    """List of (x, y, heading) or None per person at scene time t."""
    t = t % SCENARIO_S
    return [along(p['path'], (t - p['start']) * WALK) for p in PEOPLE]
