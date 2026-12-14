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
