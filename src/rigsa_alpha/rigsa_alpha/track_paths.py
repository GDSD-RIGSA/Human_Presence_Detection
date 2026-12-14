"""Live person tracks from /tracks with the path each one has walked, for the operator map."""
import math
from collections import deque

# A lost track's path stays on the map, fading, this long.
FADE_S = 5.0
# Nobody walks like this: the line breaks (None in the path) instead of crossing the map between
# two reports. A step under JUMP_MIN_STEP_M is centroid jitter, not a jump, at any speed.
JUMP_M, JUMP_SPEED_MPS, JUMP_MIN_STEP_M = 1.5, 2.5, 0.5
MIN_STEP_M = 0.1      # a new path point is kept only this far from the previous one
MAX_POINTS = 1200     # per track: two minutes of walking at 1 m/s


class TrackPaths:
    def __init__(self):
        self.tracks = {}       # track id -> [path, head, event, state, distance, last seen]
        self.last_update = None

    def update(self, tracks, now):
        """
        Record one /tracks message.

        tracks: (x, y, track id, event, state, distance) in the map frame; now: monotonic seconds.
        """
        self.last_update = now
        for x, y, track, event, state, distance in tracks:
            entry = self.tracks.get(track)
            if entry is None or now - entry[5] > FADE_S:
                entry = [deque(maxlen=MAX_POINTS), None, event, state, distance, now]
                self.tracks[track] = entry
            # The path records a point each time the person is MIN_STEP_M from the last one; the
            # head is the current position, so slow walking still builds the path.
            path, head = entry[0], (x, y)
            if path and entry[1] is not None and _jumps(entry[1], head, now - entry[5]):
                path.append(None)
                path.append(head)
            elif not path or math.dist(path[-1], head) >= MIN_STEP_M:
                path.append(head)
            entry[1:] = head, event, state, distance, now

    def snapshot(self, now, stale_s):
        """
        Tracks to draw: (track id, event, state, distance, path, age). A path is points
        (x, y), or None where the track jumped and the line must break.

        age is 0 for a track in the latest message, unless that message is older than stale_s;
        otherwise the seconds since the track was last seen. Tracks lost for FADE_S are dropped.
        """
        live_stamp = self.last_update if (
            self.last_update is not None and now - self.last_update < stale_s) else None
        out = []
        for track in [t for t, e in self.tracks.items() if now - e[5] > FADE_S]:
            del self.tracks[track]
        for track, (path, head, event, state, distance, seen) in self.tracks.items():
            age = 0.0 if seen == live_stamp else max(now - seen, 1e-3)
            points = tuple(path) if head == path[-1] else (*path, head)
            out.append((track, event, state, distance, points, age))
        return tuple(out)


def _jumps(previous, head, dt):
    """True when a track went from previous to head faster than a person walks or farther."""
    step = math.dist(previous, head)
    return step > JUMP_M or (step > JUMP_MIN_STEP_M and step > JUMP_SPEED_MPS * max(dt, 1e-3))


# Paths stored with an alert (PathRecorder): a point is kept when the person moved STORE_STEP_M
# from the last one, or STORE_STEP_S later and at least STORE_MIN_M away (a person standing still
# adds nothing; the stored path still ends at the latest report).
STORE_STEP_M, STORE_STEP_S, STORE_MIN_M = 0.2, 0.5, 0.05
STORE_MAX_POINTS = 2000
STORE_KEEP_S = 600.0     # a recorder is dropped this long after its person was last reported


class PathRecorder:
    """
    The decimated path of each alerted person, for the event store.

    A person is followed from their alert (begin) while /tracks keeps reporting them (update); the
    path breaks (None) where the track jumped, by the rule of the live map. take_dirty gives the
    paths that changed, to be stored in one batch.
    """

    def __init__(self):
        self.people = {}      # event -> [points, latest (x, y, t), changed]
        self.stamp = 0.0

    def clear(self):
        self.people.clear()

    def begin(self, event, x, y, t, trail=(), age_s=0.0):
        """
        Start following a person at their alert: position (x, y) at time t. trail is where the
        track had been, oldest first, spread over the age_s seconds before t.
        """
        if event in self.people:
            return
        points = deque(maxlen=STORE_MAX_POINTS)
        step = age_s / len(trail) if trail else 0.0
        for k, (tx, ty) in enumerate(trail):
            points.append((tx, ty, t - step * (len(trail) - k)))
        self.people[event] = [points, None, True]
        self.stamp = max(self.stamp, t)
        self.update([(event, x, y)], t)

    def update(self, rows, t):
        """rows: (event, x, y) in the map frame reported at time t; unknown events are ignored."""
        self.stamp = max(self.stamp, t)
        for event, x, y in rows:
            entry = self.people.get(event)
            if entry is None:
                continue
            points, latest = entry[0], entry[1]
            if latest is None and points:
                latest = points[-1]
            head = (x, y, t)
            entry[1], entry[2] = head, True
            if latest is not None and _jumps(latest[:2], head[:2], t - latest[2]):
                points.append(None)
                points.append(head)
            elif not points:
                points.append(head)
            else:
                step, dt = math.dist(points[-1][:2], head[:2]), t - points[-1][2]
                if step >= STORE_STEP_M or (dt >= STORE_STEP_S and step >= STORE_MIN_M):
                    points.append(head)

    def take_dirty(self):
        """event -> points (x, y, t) and None, for each person reported since the last call."""
        out = {}
        for event, entry in self.people.items():
            if not entry[2]:
                continue
            entry[2] = False
            points, head = entry[0], entry[1]
            end = () if head is None or points[-1] == head else (head,)
            out[event] = (*points, *end)
        return out

    def prune(self):
        """Forget the people not reported for STORE_KEEP_S (their paths were taken already)."""
        for event in [e for e, (points, head, _) in self.people.items()
                      if head is not None and self.stamp - head[2] > STORE_KEEP_S]:
            del self.people[event]
