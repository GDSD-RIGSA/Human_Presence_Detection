#!/usr/bin/env python3
"""Calibrate the radar mount and the radar/pose time offset from recordings of the walking B2.

Record with hardware clutter removal off so walls and furniture are visible. Frames tagged as
clutter removal on are excluded from the fit. Two things
must hold for those static returns when mount and timing are right:

  Doppler   each static point's radial velocity is the radar's own motion along its ray
            (v_radar . ray = -doppler). A wrong mount yaw or pitch, or a pose that is early or
            late, breaks that. Works on straight walking.
  Sharpness the static points of all frames, placed in the map with the odometry, pile up on
            the same walls. A wrong mount x/y/yaw or time offset smears them, but only when the
            B2 turns (straight walking can't show a constant offset).

So: offset, yaw and pitch are fitted on the Doppler residual, then x and y on the sharpness of
the accumulated static map. z and roll stay as recorded (these recordings can't tell them).

    python3 src/rigsa_alpha/tools/calibrate_mount.py <bag> [<bag> ...]
        [--mount "x y z yaw pitch roll"] [--svg walls.svg]

Best on the "B2 walks, nobody around" recording, with a few turns. The mount starts from the
bag's base_link -> radar_link, or the `mount:` of the bag's truth.yaml when present (--mount
overrides both). Prints the suggested
RADAR_MOUNT for run_remote_b2.sh and the --pose-offset for replay_walk.py, each with the range
of values that score within 1 % of the best: a wide range means this recording can't tell.
Offline only: reads bags, publishes nothing.
"""
import argparse
import math
import os
import sys
from xml.sax.saxutils import escape

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)

from rigsa_alpha.common import read_cloud_full, transform_matrix   # noqa: E402
from rigsa_alpha.detector_node import cloud_clutter_removal   # noqa: E402
from replay_walk import Recording, load_truth, stamp_ns   # noqa: E402

HALF_DT = 0.1         # s, radar velocity by centred difference over 2 * HALF_DT
MIN_SPEED = 0.15      # m/s, slower frames carry no Doppler information
MIN_RANGE, MAX_RANGE = 0.3, 6.5
CLIP = 0.3            # m/s, larger Doppler residuals are people or multipath (truncated loss)
STATIC = 0.15         # m/s, residual under which a point counts as static for the map
WALL_DOPPLER_SLACK = 1.5  # the wall-map fit keeps the Doppler cost within this factor of its best
CELL = 0.05           # m, sharpness grid ...
BLUR = 0.075          # m, ... blurred by this (sigma)
WITHIN = 0.01         # report the values scoring within 1 % of the best
PASSES = 3
MIN_TURN_DEG = 45     # turning this much in total lets the wall map fix the offset and x/y
# name: (half search width, step)
SEARCH = {'offset': (0.5, 0.02), 'yaw': (math.radians(15), math.radians(0.5)),
          'pitch': (math.radians(25), math.radians(1.0)), 'x': (0.3, 0.02), 'y': (0.3, 0.02)}
DOPPLER_PARAMS = ('offset', 'yaw', 'pitch')
MAP_PARAMS = ('x', 'y')
MOUNT_KEYS = ('x', 'y', 'z', 'yaw', 'pitch', 'roll')


def mount_matrix(x, y, z, yaw, pitch, roll):
    """base_link -> radar_link, ROS fixed-axis roll/pitch/yaw (R = Rz Ry Rx); +pitch: nose down"""
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    T = np.eye(4)
    T[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    T[:3, 3] = x, y, z
    return T


def matrix_mount(T):
    """(x, y, z, yaw, pitch, roll) of a 4x4 transform."""
    R = T[:3, :3]
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    return (float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), math.atan2(R[1, 0], R[0, 0]), pitch,
            math.atan2(R[2, 1], R[2, 2]))


class Data:
    """One recording's radar points (radar frame) and base_link poses per time offset."""

    def __init__(self, rec, max_range=MAX_RANGE):
        from rclpy.time import Time
        self.rec, self.name = rec, rec.name
        self.frame = rec.clouds[0].header.frame_id if rec.clouds else 'radar_link'
        self.stamps = np.array([stamp_ns(c.header.stamp) for c in rec.clouds], dtype=np.int64)
        pts, idx = [], []
        for k, c in enumerate(rec.clouds):
            if cloud_clutter_removal(c) == 1.0:
                continue
            p = read_cloud_full(c).astype(float)
            r = np.linalg.norm(p[:, :3], axis=1)
            p = p[(r > MIN_RANGE) & (r < max_range)]
            pts.append(p)
            idx.append(np.full(len(p), k))
        self.pts = np.vstack(pts) if pts else np.zeros((0, 5))
        self.idx = np.concatenate(idx) if idx else np.zeros(0, dtype=int)
        try:
            tf = rec.buffer.lookup_transform('base_link', self.frame, Time())
            self.bag_mount = matrix_mount(transform_matrix(tf.transform))
        except Exception:   # noqa: BLE001 - tf2 raises several kinds; no mount in the bag
            self.bag_mount = None
        self._poses = {}
        lo, hi = -SEARCH['offset'][0], SEARCH['offset'][0]
        # frames with a pose over the whole offset search, so every candidate scores the same
        self.valid = self._lookup(lo)[1] & self._lookup(hi)[1]

    def _lookup(self, offset):
        key = offset = round(float(offset), 3)          # 1 ms is finer than the pose stream
        if key not in self._poses:
            from rclpy.time import Time
            from tf2_ros import TransformException
            n = len(self.stamps)
            poses, ok = np.tile(np.eye(4), (n, 3, 1, 1)), np.ones(n, dtype=bool)
            for k, ns in enumerate(self.stamps):
                for j, dt in enumerate((-HALF_DT, 0.0, HALF_DT)):
                    when = Time(nanoseconds=int(ns + round((offset + dt) * 1e9)))
                    try:
                        tf = self.rec.buffer.lookup_transform('map', 'base_link', when)
                    except TransformException:
                        ok[k] = False
                        break
                    poses[k, j] = transform_matrix(tf.transform)
            self._poses[key] = poses, ok
        return self._poses[key]

    def geometry(self, mount, offset):
        """Map positions, predicted static Doppler and radar speed per point (valid frames)."""
        poses, _ = self._lookup(offset)
        Tb = mount_matrix(*mount)
        keep = self.valid[self.idx]
        idx, p = self.idx[keep], self.pts[keep]
        q = p[:, :3] @ Tb[:3, :3].T + Tb[:3, 3]                       # base_link frame
        R, t = poses[:, 1, :3, :3], poses[:, 1, :3, 3]
        origin = np.einsum('fij,j->fi', poses[:, :, :3, :3].reshape(-1, 3, 3), Tb[:3, 3])
        origin = origin.reshape(len(poses), 3, 3) + poses[:, :, :3, 3]   # radar origin in map
        vel = (origin[:, 2] - origin[:, 0]) / (2 * HALF_DT)
        world = np.einsum('mij,mj->mi', R[idx], q) + t[idx]
        ray = world - origin[idx, 1]
        u = ray / np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-6)
        pred = -np.einsum('mi,mi->m', u, vel[idx])
        speed = np.linalg.norm(vel[idx, :2], axis=1)
        return world, pred, p[:, 4], speed, origin[idx, 1]


def doppler_cost(datas, mount, offset):
    """Mean truncated squared Doppler residual (m/s)^2 of moving frames; None without any."""
    res = []
    for d in datas:
        _, pred, meas, speed, _ = d.geometry(mount, offset)
        res.append((meas - pred)[speed >= MIN_SPEED])
    res = np.concatenate(res) if res else np.zeros(0)
    if not len(res):
        return None
    return float(np.mean(np.minimum(res ** 2, CLIP ** 2)))


def static_masks(datas, mount, offset):
    out = []
    for d in datas:
        _, pred, meas, speed, _ = d.geometry(mount, offset)
        # still frames can't separate static from moving: take only frames with known motion
        out.append((np.abs(meas - pred) < STATIC) & (speed >= MIN_SPEED))
    return out


def entropy(xy):
    """Shannon entropy (nats) of the points' 2D histogram, blurred by BLUR (lower = sharper).

    The blur makes it change smoothly with the mount instead of jumping at cell borders.
    """
    from scipy.ndimage import gaussian_filter
    if not len(xy):
        return 0.0
    cells = np.floor(xy / CELL).astype(np.int64)
    cells -= cells.min(axis=0) - 4
    grid = np.zeros(cells.max(axis=0) + 5)
    np.add.at(grid, (cells[:, 0], cells[:, 1]), 1.0)
    p = gaussian_filter(grid, BLUR / CELL)
    p = p[p > 1e-12] / p.sum()
    return float(-np.sum(p * np.log(p)))


def map_cost(datas, masks, mount, offset):
    """Summed map entropy of the static points (lower = sharper walls)."""
    return sum(entropy(d.geometry(mount, offset)[0][m, :2]) for d, m in zip(datas, masks))


def candidates(name, center):
    half, step = SEARCH[name]
    n = int(round(half / step))
    return center + step * np.arange(-n, n + 1)


def as_state(mount, offset):
    return dict(zip(MOUNT_KEYS, mount), offset=offset)


def state_args(state):
    return tuple(state[k] for k in MOUNT_KEYS), state['offset']


def sweep(cost, state, name, center=None):
    """[(value, cost)] of one parameter around center (default: the current value)."""
    out = []
    for v in candidates(name, state[name] if center is None else center):
        trial = dict(state, **{name: float(v)})
        c = cost(*state_args(trial))
        if c is not None:
            out.append((float(v), c))
    return out


def descend(cost, state, names, passes=PASSES):
    """Coordinate descent on a grid around the start, until nothing moves or after passes."""
    start = dict(state)
    for _ in range(passes):
        moved = False
        for name in names:
            curve = sweep(cost, state, name, center=start[name])
            if curve:
                best = min(curve, key=lambda vc: vc[1])[0]
                moved |= best != state[name]
                state[name] = best
        if not moved:
            break
    return state


def polish(cost, state, names):
    """Nelder-Mead from state over names (continuous), kept inside the search ranges."""
    from scipy.optimize import minimize
    start = dict(state)
    x0 = np.array([state[n] for n in names], dtype=float)
    simplex = [x0] + [x0 + np.eye(len(names))[k] * 4 * SEARCH[n][1] for k, n in enumerate(names)]

    def f(v):
        trial = dict(state, **dict(zip(names, v)))
        if any(abs(trial[n] - start[n]) > SEARCH[n][0] for n in names if n != 'offset') or \
                abs(trial['offset']) > SEARCH['offset'][0]:
            return 1e9
        c = cost(*state_args(trial))
        return 1e9 if c is None else c

    res = minimize(f, x0, method='Nelder-Mead',
                   options=dict(initial_simplex=np.array(simplex), xatol=1e-4, fatol=1e-10,
                                maxiter=200 * len(names)))
    return dict(state, **{n: float(v) for n, v in zip(names, res.x)})


def curves_at(cost, state, names):
    """One-parameter curves through state (the others held), for the "within 1 %" ranges."""
    return {name: sweep(cost, state, name) for name in names}


def within(curve, frac=WITHIN):
    """(lo, hi) of the values scoring within frac of the best; at the edge = unbounded."""
    best = min(c for _, c in curve)
    good = [v for v, c in curve if c <= best + frac * abs(best)]
    lo, hi = min(good), max(good)
    edge = lo <= curve[0][0] or hi >= curve[-1][0]
    return lo, hi, edge


def floor_slope(datas, masks, mount, offset):
    """Rise (m per m) of the lowest static returns with range, and their mean height (m)."""
    rs, zs = [], []
    for d, m in zip(datas, masks):
        world, _, _, _, origin = d.geometry(mount, offset)
        rng = np.hypot(*(world[m, :2] - origin[m, :2]).T)
        z = world[m, 2]
        for lo in np.arange(1.0, MAX_RANGE, 0.5):
            sel = (rng >= lo) & (rng < lo + 0.5)
            if sel.sum() >= 20:
                rs.append(lo + 0.25)
                zs.append(np.percentile(z[sel], 5))
    if len(rs) < 3:
        return None
    slope, icpt = np.polyfit(rs, zs, 1)
    return float(slope), float(np.mean(zs))


def motion_summary(datas):
    """Seconds moving, total |turn| (deg) of base_link over the recordings."""
    moving, turn = 0.0, 0.0
    for d in datas:
        poses, _ = d._lookup(0.0)
        P = poses[d.valid, 1]
        if len(P) < 2:
            continue
        yaw = np.unwrap(np.arctan2(P[:, 1, 0], P[:, 0, 0]))
        turn += float(np.sum(np.abs(np.diff(yaw))))
        dt = np.diff(d.stamps[d.valid]) * 1e-9
        step = np.linalg.norm(np.diff(P[:, :2, 3], axis=0), axis=1)
        moving += float(np.sum(dt[step / np.maximum(dt, 1e-3) >= MIN_SPEED]))
    return moving, math.degrees(turn)


def render_svg(data, mask_before, before, mask_after, after, title):
    """Accumulated static map of one recording with the bag mount and the calibrated one."""
    panels = []
    for label, (mount, offset), mask in (('bag mount', before, mask_before),
                                         ('calibrated', after, mask_after)):
        world = data.geometry(mount, offset)[0][mask, :2]
        cells, counts = (np.unique(np.floor(world / CELL).astype(np.int64), axis=0,
                                   return_counts=True) if len(world) else
                         (np.zeros((0, 2), dtype=np.int64), np.zeros(0)))
        panels.append((label, cells, counts, entropy(world)))
    allc = np.vstack([c for _, c, _, _ in panels] + [np.zeros((1, 2), dtype=np.int64)])
    lo, hi = allc.min(axis=0) - 5, allc.max(axis=0) + 5
    side, pad, top = 440, 20, 60
    scale = (side - 2 * pad) / max(hi - lo)
    width, height = 2 * side, side + top
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}">', f'<rect width="{width}" height="{height}" '
             'fill="white"/>', '<g font-family="sans-serif" font-size="13" fill="#263238">',
             f'<text x="{pad}" y="22">{escape(title)}</text>']
    for k, (label, cells, counts, ent) in enumerate(panels):
        x0 = k * side
        parts.append(f'<text x="{x0 + pad}" y="44">{label} · map entropy {ent:.2f} '
                     '(lower = sharper)</text>')
        peak = max(1, np.percentile(counts, 95)) if len(counts) else 1
        for (cx, cy), n in zip(cells, counts):
            a = x0 + pad + (cx - lo[0]) * scale
            b = top + side - pad - (cy - lo[1] + 1) * scale
            parts.append(f'<rect x="{a:.1f}" y="{b:.1f}" width="{max(scale, 1):.1f}" '
                         f'height="{max(scale, 1):.1f}" fill="#263238" '
                         f'fill-opacity="{min(1.0, 0.15 + n / peak):.2f}"/>')
    return '\n'.join([*parts, '</g></svg>']) + '\n'


def fmt(name, v):
    if name in ('yaw', 'pitch', 'roll'):
        return f'{math.degrees(v) + 0.0:.1f}°'.replace('-0.0°', '0.0°')
    if name == 'offset':
        return f'{v:+.2f} s'
    return f'{v + 0.0:.2f} m'.replace('-0.00 m', '0.00 m')


def calibrate(datas, mount, offset=0.0, turned=None):
    """Best state, the per-parameter curves, the wall-map cross-checks and the static masks.

    Doppler fits offset, yaw and pitch. When the B2 turned (turned >= MIN_TURN_DEG), the wall
    map is far sharper on the time offset, so it takes the offset (and x, y) and Doppler then
    refits yaw and pitch at that offset.
    """
    state = as_state(mount, offset)
    if doppler_cost(datas, *state_args(state)) is None:
        raise SystemExit('no usable radar returns while the B2 moved at least %.2f m/s: '
                         'walk with hardware clutter removal off' % MIN_SPEED)
    if turned is None:
        turned = motion_summary(datas)[1]

    def dop(m, o):
        return doppler_cost(datas, m, o)

    state = descend(dop, state, DOPPLER_PARAMS, passes=2)
    state = polish(dop, state, DOPPLER_PARAMS)
    masks = static_masks(datas, *state_args(state))
    dop_best = dop(*state_args(state))

    def walls(m, o):
        # the wall map alone is degenerate when the B2 turns in place (a radar moved onto the
        # turn axis sees no motion at all): it may only choose among mounts the Doppler accepts
        c = dop(m, o)
        if c is None or c > WALL_DOPPLER_SLACK * dop_best:
            return None
        return map_cost(datas, masks, m, o)

    fitted = {n: 'Doppler' for n in DOPPLER_PARAMS}
    if turned >= MIN_TURN_DEG:
        state['offset'] = round(state['offset'] / SEARCH['offset'][1]) * SEARCH['offset'][1]
        state = descend(walls, state, ('offset',) + MAP_PARAMS, passes=6)
        state = polish(dop, state, ('yaw', 'pitch'))
        masks = static_masks(datas, *state_args(state))
        state = descend(walls, state, ('offset',) + MAP_PARAMS, passes=6)
        fitted.update(offset='wall map')
    else:
        state = descend(walls, state, MAP_PARAMS, passes=6)
    fitted.update(x='wall map', y='wall map')
    curves = curves_at(dop, state, ('yaw', 'pitch'))
    curves.update(curves_at(walls, state, MAP_PARAMS + ('offset',) if fitted['offset'] ==
                            'wall map' else MAP_PARAMS))
    if fitted['offset'] == 'Doppler':
        curves.update(curves_at(dop, state, ('offset',)))
    # cross-checks: the other measure's view of yaw and the offset
    checks = {'yaw': ('wall map', sweep(walls, state, 'yaw'))}
    checks['offset'] = (('Doppler', sweep(dop, state, 'offset')) if fitted['offset'] == 'wall map'
                        else ('wall map', sweep(walls, state, 'offset')))
    return state, curves, checks, masks, fitted


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bags', nargs='+')
    ap.add_argument('--topic', default='/radar/live_points')
    ap.add_argument('--mount', help='start mount "x y z yaw pitch roll" (default: from the bag)')
    ap.add_argument('--max-range', type=float, default=MAX_RANGE)
    ap.add_argument('--svg', help='static map before/after of the first bag')
    a = ap.parse_args()
    datas = []
    for bag in a.bags:
        d = Data(Recording(bag, a.topic), a.max_range)
        fixed = load_truth(os.path.join(bag, 'truth.yaml'))['mount']
        if fixed:   # recorded wrong and corrected in truth.yaml, as replay_walk.py reads it
            d.bag_mount = tuple(float(v) for v in fixed.split())
            print(f'   {d.name}: mount from truth.yaml = {fixed}')
        datas.append(d)
    if a.mount:
        mount = tuple(float(v) for v in a.mount.split())
        if len(mount) != 6:
            raise SystemExit('--mount needs 6 numbers: x y z yaw pitch roll')
    else:
        found = [d.bag_mount for d in datas if d.bag_mount]
        if not found:
            raise SystemExit('no base_link -> radar_link in the bags: pass --mount')
        mount = found[0]
    for d in datas:
        print(f'== {d.name}: {len(d.stamps)} clouds, {int(d.valid.sum())} with a pose, '
              f'{len(d.pts)} points')
    moving, turned = motion_summary(datas)
    print(f'   B2 moving {moving:.1f} s, turned {turned:.0f}° in total')
    start = as_state(mount, 0.0)
    before_cost = doppler_cost(datas, *state_args(start))
    state, curves, checks, masks, fitted = calibrate(datas, mount, turned=turned)
    after_cost = doppler_cost(datas, *state_args(state))
    masks_before = static_masks(datas, *state_args(start))

    def static_share(st):
        n = sum(int(m.sum()) for m in static_masks(datas, *state_args(st)))
        total = sum(int((d.geometry(*state_args(st))[3] >= MIN_SPEED).sum()) for d in datas)
        return n / total if total else 0.0

    def rms(cost):   # None: no frame of the radar moves fast enough at that mount (turn in place)
        return '-' if cost is None else f'{math.sqrt(cost):.3f}'

    print(f'   Doppler residual (rms, truncated at {CLIP} m/s): '
          f'{rms(before_cost)} -> {rms(after_cost)} m/s; '
          f'static share {100 * static_share(start):.0f} % -> {100 * static_share(state):.0f} %')
    print(f'   {"":8} {"bag":>9} {"best":>9}   within 1 % of best     fitted on')
    for name in ('offset', 'yaw', 'pitch', 'x', 'y'):
        if not curves[name]:
            print(f'   {name:8} {fmt(name, start[name]):>9} {fmt(name, state[name]):>9}   '
                  f'no data{"":13}{fitted[name]}')
            continue
        lo, hi, edge = within(curves[name])
        note = '  (not constrained here)' if edge else ''
        if name in MAP_PARAMS and turned < 45:
            note = '  (needs turns)' if edge else note
        print(f'   {name:8} {fmt(name, start[name]):>9} {fmt(name, state[name]):>9}   '
              f'{fmt(name, lo)} .. {fmt(name, hi)}{"":3}{fitted[name]}{note}')
    for name, (by, curve) in checks.items():
        if curve:
            best = min(curve, key=lambda vc: vc[1])[0]
            lo, hi, edge = within(curve)
            print(f'   check: the {by} alone puts {name} at {fmt(name, best)} '
                  f'({fmt(name, lo)} .. {fmt(name, hi)})'
                  + ('; not constrained here' if edge else ''))
    floor = floor_slope(datas, masks, *state_args(state))
    if floor:
        slope, z = floor
        print(f'   lowest static returns: {100 * slope:+.1f} cm higher per m of range, mean '
              f'height {z:.2f} m. If they are the floor or the foot of walls, the pitch is off by '
              f'about {math.degrees(math.atan(slope)):+.1f}° (add it; + = nose down)')
    m = tuple(state[k] for k in MOUNT_KEYS)
    print('   z and roll kept from the start mount.')
    print(f'RADAR_MOUNT="{" ".join("%.3f" % v for v in m)}"')
    print(f'replay with: --pose-offset {state["offset"]:.2f}')
    if a.svg:
        with open(a.svg, 'w') as f:
            f.write(render_svg(datas[0], masks_before[0], state_args(start), masks[0],
                               state_args(state), f'{datas[0].name}: accumulated static returns'))
        print(f'wrote {a.svg}')


if __name__ == '__main__':
    main()
