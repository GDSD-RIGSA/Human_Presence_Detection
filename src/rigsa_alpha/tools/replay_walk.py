#!/usr/bin/env python3
"""Replay operator recordings of the walking B2 through the real-B2 detector, offline.

Record on the operator machine while real_b2.launch.py runs (scripts/b2_session.sh rec <scene>
does this):

    ros2 bag record -o ~/rigsa_bags/<scene> /radar/live_points /tf /tf_static /alerts /scene_mark

and mark what really happens with tools/scene_mark.py while recording.

Then, with Humble and the workspace sourced:

    python3 src/rigsa_alpha/tools/replay_walk.py <bag> [<bag> ...] [--expect N]
        [--set key=value ...] [--sweep key=v1,v2,... ...] [--pose-offset S]
        [--csv runs.csv] [--svg walk.svg]

Each cloud is placed with the recording's own TF at its stamp, as detector_node does live, with the
field tuning of real_b2.launch.py (REAL_RADAR_TRACKING + params/room_improved.yaml +
REAL_B2_FIELD, no map, no wall mask). Replay uses the full TF history and skips clouds with no
stamped pose; live waits up to 3 s and can then fall back to the latest pose available to it.
  --set       detector parameter overrides (any detector_node parameter)
  --sweep     every combination of the listed values, one result row per run
  --pose-offset  look the pose up S seconds later (negative: earlier), to probe radar/pose timing
  --expect    number of different people who walked in each recording; other alert counts are
              marked
  --csv       one row per bag and run; --svg  map of the first run of the first bag
  --truth     ground truth for every bag (default: <bag>/truth.yaml when present)
"Still tracks" are confirmed tracks that stayed within STILL_M for at least STILL_S: likely
furniture or walls rather than people.

Ground truth comes from the /scene_mark marks recorded in the bag (tools/scene_mark.py) and an
optional truth.yaml in the bag folder, which can add the marks that were forgotten and correct a
mount that was recorded wrong (--mount overrides it):

    people: 1                  # different people in the recording (what --expect says)
    marks:                     # extra marks, t in seconds from the first radar cloud
      - {t: 4.0, label: people 1}
      - {t: 21.5, label: people 0}
    mount: "0.34 0 0.30 0 0 3.14159"   # base_link -> radar_link, RADAR_MOUNT order
    bag_marks: false           # ignore the marks recorded in the bag (they were wrong)

Mark labels: "people N" = from now on N people are in the radar's view; "spot X Y" = from now
on the person stands on a floor mark X m ahead of and Y m left of where the B2 started, until
the next mark. Anything else is a note. With marks the run also reports:
  coverage   share of the marked people tracked, averaged across frames with N >= 1
  seen       same as coverage, but only counts confirmed tracks hit in the last 0.5 s
  ghosts     share of frames with more tracks than people in view (any N, including 0)
  false      alerts raised while the marks say nobody is in view
  confirm    seconds from each "people N" increase until N people are tracked
  extra IDs  different confirmed IDs while people were in view, minus people
  spot       median distance from each floor mark to the nearest track, and the median offset
             (ahead, left) of the track from the mark: a constant offset points at the mount
"""
import argparse
from collections import deque
import csv
import itertools
import json
import math
import os
import sys
from xml.sax.saxutils import escape

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))

from rigsa_alpha.common import quat_to_yaw   # noqa: E402
from rigsa_alpha.detection import REAL_B2_FIELD, REAL_RADAR_TRACKING, Detector   # noqa: E402
from rigsa_alpha.detector_node import (   # noqa: E402
    BASE_VELOCITY_TOPIC, DEFAULT_TUNING, base_velocity_sample, cloud_clutter_removal,
    cloud_in_map, cloud_pose, cloud_pose_time, cloud_radar_velocities, relative_to)
from replay_room import load_params   # noqa: E402

PARAMS_YAML = os.path.join(HERE, '..', 'params', 'room_improved.yaml')
STILL_M, STILL_S = 0.6, 3.0
FOV_HALF_DEG = 60.0
MAP_MAX_RANGE_M = 9.0   # AWR1443 range when the detector sets no max_range
TELEPORT_JUMP_M, TELEPORT_SPEED_MPS = 1.5, 2.5
INHERIT_GAP_S, INHERIT_HOLD_M = 1.0, 1.5
SEEN_S = 0.5
MARK_TOPIC = '/scene_mark'
SPOT_HIT_M = 1.5      # m, a track farther than this from a floor mark does not count for it
COLORS = ('#0072b2', '#009e73', '#cc79a7', '#e69f00', '#56b4e9', '#6b5b95')


def field_params(params_yaml=PARAMS_YAML):
    """Detector tuning of real_b2.launch.py."""
    params = dict(REAL_RADAR_TRACKING)
    params.update(load_params(params_yaml))
    params.update(REAL_B2_FIELD)
    return params


def parse_value(key, text):
    if key not in DEFAULT_TUNING:
        raise SystemExit(f'unknown detector parameter {key!r}; one of: '
                         + ', '.join(sorted(DEFAULT_TUNING)))
    return yaml.safe_load(text)


def parse_overrides(items):
    out = {}
    for item in items:
        key, _, value = item.partition('=')
        out[key] = parse_value(key, value)
    return out


def parse_sweeps(items):
    """[(key, [values])] from 'key=v1,v2' items."""
    out = []
    for item in items:
        key, _, values = item.partition('=')
        out.append((key, [parse_value(key, v) for v in values.split(',') if v]))
    return out


def stamp_ns(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


class Recording:
    """Radar clouds, TF and the live run's alerts of one rosbag2 folder."""

    def __init__(self, path, topic='/radar/live_points'):
        import rosbag2_py
        from rclpy.duration import Duration
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
        from tf2_ros import Buffer
        self.name = os.path.basename(os.path.normpath(path))
        with open(os.path.join(path, 'metadata.yaml')) as f:
            storage = yaml.safe_load(f)['rosbag2_bagfile_information']['storage_identifier']
        reader = rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage),
                    rosbag2_py.ConverterOptions(input_serialization_format='cdr',
                                                output_serialization_format='cdr'))
        types = {t.name: t.type for t in reader.get_all_topics_and_types()}
        if topic not in types:
            raise SystemExit(f'{path}: no {topic} (topics: {", ".join(sorted(types))})')
        wanted = [t for t in (topic, '/tf', '/tf_static', '/alerts', MARK_TOPIC) if t in types]
        reader.set_filter(rosbag2_py.StorageFilter(
            topics=wanted + ([BASE_VELOCITY_TOPIC] if BASE_VELOCITY_TOPIC in types else [])))
        msgs = {t: [] for t in wanted}
        received = {t: [] for t in wanted}
        self.base_velocities = []
        while reader.has_next():
            name, data, recv_ns = reader.read_next()
            msg = deserialize_message(data, get_message(types[name]))
            if name == BASE_VELOCITY_TOPIC:
                sample = base_velocity_sample(msg)
                if sample is not None:
                    self.base_velocities.append(sample)
            else:
                msgs[name].append(msg)
                received[name].append(recv_ns)
        self.base_velocities.sort()
        self.clouds = sorted(msgs[topic], key=lambda m: stamp_ns(m.header.stamp))
        transforms = [t for m in msgs.get('/tf', []) for t in m.transforms]
        stamps = [stamp_ns(m.header.stamp) for m in self.clouds] + [
            stamp_ns(t.header.stamp) for t in transforms]
        span_s = (max(stamps) - min(stamps)) * 1e-9 if stamps else 0.0
        self.duration = ((stamp_ns(self.clouds[-1].header.stamp)
                          - stamp_ns(self.clouds[0].header.stamp)) * 1e-9 if self.clouds else 0.0)
        # keep the whole recording: the default cache drops TF older than 10 s
        self.buffer = Buffer(cache_time=Duration(seconds=span_s + 60.0))
        for m in msgs.get('/tf_static', []):
            for t in m.transforms:
                self.buffer.set_transform_static(t, 'bag')
        for t in transforms:
            self.buffer.set_transform(t, 'bag')
        # marks: their time is relative to the first cloud on the operator's clock (bag time)
        first_recv = min(received[topic]) if received[topic] else 0
        self.marks = [parse_mark(m.data, recv, first_recv)
                      for m, recv in zip(msgs.get(MARK_TOPIC, []), received.get(MARK_TOPIC, []))]
        # a mark tool left running from an earlier recording hands its old marks over
        self.marks = sorted((m for m in self.marks if -5.0 <= m[0] <= self.duration + 5.0),
                            key=lambda m: m[0])
        self.live_alerts = []
        for m in msgs.get('/alerts', []):
            try:
                self.live_alerts.append(json.loads(m.data))
            except ValueError:
                pass


def parse_mark(data, recv_ns, first_recv_ns):
    """(t, label) of a /scene_mark message: JSON {"t": unix s, "label": ...} or a plain label.

    t is in seconds from the first radar cloud's arrival. tools/scene_mark.py sends the press
    time, so a mark kept by a late-joining recorder still lands where it was made; a plain
    label (ros2 topic pub) counts from when the recorder got it.
    """
    try:
        obj = json.loads(data)
        return float(obj['t']) - first_recv_ns * 1e-9, str(obj['label']).strip()
    except (ValueError, TypeError, KeyError):
        return (recv_ns - first_recv_ns) * 1e-9, data.strip()


def load_truth(path):
    """{'people': N or None, 'marks': [(t, label)], 'mount': text or None, 'bag_marks': bool}
    from a truth.yaml; empty when absent."""
    if not path or not os.path.exists(path):
        return dict(people=None, marks=[], mount=None, bag_marks=True)
    with open(path) as f:
        doc = yaml.safe_load(f) or {}
    marks = [(float(m['t']), str(m['label']).strip()) for m in doc.get('marks') or []]
    return dict(people=doc.get('people'), marks=marks, mount=doc.get('mount'),
                bag_marks=bool(doc.get('bag_marks', True)))


def truth_marks(rec, truth):
    """The recording's marks plus truth.yaml's, or truth.yaml's alone with bag_marks: false."""
    return sorted((rec.marks if truth['bag_marks'] else []) + truth['marks'])


def mark_command(label):
    """('people', N), ('spot', (x, y)) or ('note', label) for a mark label."""
    words = label.split()
    try:
        if len(words) == 2 and words[0] == 'people' and int(words[1]) >= 0:
            return 'people', int(words[1])
        if len(words) == 3 and words[0] == 'spot':
            return 'spot', (float(words[1]), float(words[2]))
    except ValueError:
        pass
    return 'note', label


def segments(marks, duration):
    """Spans [t0, t1) with the people in view (None before the first "people" mark) and the
    floor mark being stood on (None, or (x, y) ahead/left of the B2 start)."""
    out, people, spot, start = [], None, None, 0.0
    for t, label in sorted(marks):
        t = min(max(t, 0.0), duration)
        if t > start:
            out.append((start, t, people, spot))
        start, spot = t, None          # a floor mark lasts until the next mark of any kind
        kind, value = mark_command(label)
        if kind == 'people':
            people = value
        elif kind == 'spot':
            spot = value
    if duration > start:
        out.append((start, duration, people, spot))
    return out


def evaluate(run, marks, duration, people=None):
    """Scores of one run against the marks (see the module doc); {} without "people" marks."""
    spans = segments(marks, duration)
    if not any(n is not None for _, _, n, _ in spans):
        return {}
    frames = run['frames']

    def span_of(t):
        for span in spans:
            if span[0] <= t < span[1]:
                return span
        return spans[-1] if spans and t >= spans[-1][0] else None

    covered = evidence = counted = ghosts = judged = 0
    ids = set()
    for t, tracks in frames:
        span = span_of(t)
        if span is None or span[2] is None:
            continue
        n = span[2]
        judged += 1
        ghosts += len(tracks) > n
        if n:
            counted += 1
            covered += min(len(tracks), n) / n
            evidence += min(sum(recent for _, _, _, recent in tracks), n) / n
            ids.update(tid for tid, _, _, _ in tracks)
    false = sum(1 for a in run['alerts']
                if (span_of(a['t']) or (0, 0, None))[2] == 0)
    confirm, prev = [], 0
    for t0, t1, n, _ in spans:
        if n is not None and n > prev:
            hit = next((t for t, tracks in frames if t0 <= t < t1 and len(tracks) >= n), None)
            confirm.append(None if hit is None else hit - t0)
        prev = n if n is not None else prev
    spot_err, spot_bias, spot_frames, spot_hits = [], [], 0, 0
    if run['robot'] and any(sp for *_, sp in spans):
        x0, y0, yaw0 = run['robot'][0]
        c, s = math.cos(yaw0), math.sin(yaw0)
        for t0, t1, _, sp in spans:
            if sp is None:
                continue
            mx, my = x0 + c * sp[0] - s * sp[1], y0 + s * sp[0] + c * sp[1]
            for t, tracks in frames:
                if not t0 <= t < t1:
                    continue
                spot_frames += 1
                if not tracks:
                    continue
                d, x, y = min((math.hypot(x - mx, y - my), x, y) for _, x, y, _ in tracks)
                if d > SPOT_HIT_M:
                    continue
                spot_hits += 1
                spot_err.append(d)
                dx, dy = x - mx, y - my
                spot_bias.append((c * dx + s * dy, -s * dx + c * dy))   # in the start frame
    out = dict(coverage=covered / counted if counted else None,
               seen=evidence / counted if counted else None,
               ghosts=ghosts / judged if judged else None, false_alerts=false,
               confirm_s=confirm, extra_ids=(len(ids) - people if people is not None else None),
               spot_frames=spot_frames, spot_hit=spot_hits / spot_frames if spot_frames else None,
               spot_err_m=float(np.median(spot_err)) if spot_err else None,
               spot_bias=(tuple(float(v) for v in np.median(spot_bias, axis=0))
                          if spot_bias else None))
    return out


def format_scores(sc):
    def pct(v):
        return '-' if v is None else f'{100 * v:.0f} %'
    conf = ', '.join('never' if c is None else f'{c:.1f} s' for c in sc['confirm_s']) or '-'
    line = (f'coverage {pct(sc["coverage"])}, seen {pct(sc["seen"])}, '
            f'ghosts {pct(sc["ghosts"])} of frames, '
            f'{sc["false_alerts"]} false alert(s), confirm {conf}')
    if sc['extra_ids'] is not None:
        line += f', {sc["extra_ids"]:+d} extra ID(s)'
    if sc['spot_frames']:
        err = '-' if sc['spot_err_m'] is None else f'{sc["spot_err_m"]:.2f} m'
        bias = ('' if sc['spot_bias'] is None else
                ', track off by %.2f m ahead, %.2f m left' % sc['spot_bias'])
        line += f'\n     floor marks: tracked {pct(sc["spot_hit"])}, median error {err}{bias}'
    return line


def csv_scores(sc):
    """Flat CSV columns of evaluate()'s scores (empty without marks)."""
    def num(v, digits=3):
        return '' if v is None else round(v, digits)
    bias = sc.get('spot_bias') or (None, None)
    return dict(coverage=num(sc.get('coverage')), seen=num(sc.get('seen')),
                ghost_frames=num(sc.get('ghosts')),
                false_alerts=sc.get('false_alerts', ''),
                confirm_s=' '.join('never' if c is None else f'{c:.2f}'
                                   for c in sc.get('confirm_s', [])),
                extra_ids=num(sc.get('extra_ids')), spot_hit=num(sc.get('spot_hit')),
                spot_err_m=num(sc.get('spot_err_m')), spot_ahead_m=num(bias[0]),
                spot_left_m=num(bias[1]))


def replay(rec, params, pose_offset=0.0):
    """Run the detector over a recording; returns a dict of alerts, tracks and counts."""
    return next(replay_many(rec, (params,), pose_offset))


def replay_many(rec, configs, pose_offset=0.0):
    """Yield runs in config order, sharing cloud transforms and each ego velocity source."""
    detectors = deque(Detector(None, **params) for params in configs)
    if not detectors:
        return
    sources = {det.b2_velocity for det in detectors if det.needs_sensor_velocity}
    t0 = stamp_ns(rec.clouds[0].header.stamp) * 1e-9 if rec.clouds else 0.0
    skipped = [0, 0]  # missing TF, tilted
    inputs = _replay_inputs(rec, pose_offset, sources, skipped)
    if len(detectors) > 1:
        inputs = list(inputs)
    while detectors:
        yield _replay_frames(detectors.popleft(), inputs, t0, skipped)


def _replay_inputs(rec, pose_offset, sources, skipped):
    from tf2_ros import TransformException
    offset_ns = round(pose_offset * 1e9)
    samples = rec.base_velocities if True in sources else ()
    for msg in rec.clouds:
        frame = msg.header.frame_id
        when = cloud_pose_time(msg.header.stamp, offset_ns)
        if when is None:
            skipped[0] += 1
            continue
        try:
            tf_radar, tf_robot = cloud_pose(rec.buffer, frame, when)
        except TransformException:
            skipped[0] += 1
            continue
        pts, T = cloud_in_map(msg, tf_radar)
        if pts is None:
            skipped[1] += 1
            continue
        sensor_xy = T[:2, 3]
        velocities = (cloud_radar_velocities(
            rec.buffer, msg, when, samples=samples, sensor_xy=sensor_xy,
            robot=tf_robot.translation, need_tf=False in sources) if sources else (None, None))
        t = stamp_ns(msg.header.stamp) * 1e-9
        robot = (tf_robot.translation.x, tf_robot.translation.y, quat_to_yaw(tf_robot.rotation))
        yield (t, robot, pts, sensor_xy, math.atan2(T[1, 0], T[0, 0]), velocities,
               cloud_clutter_removal(msg) == 1.0)


def _replay_frames(det, inputs, t0, skipped):
    alerts, tracks, robot_path, frames, steps = [], {}, [], [], {}
    for t, robot, pts, sensor_xy, sensor_yaw, velocities, clutter_removed in inputs:
        robot_path.append(robot)
        velocity = velocities[det.b2_velocity] if det.needs_sensor_velocity else None
        for tr in det.update(pts, t, sensor_xy=sensor_xy, sensor_vel=velocity,
                             clutter_removed=clutter_removed):
            dist, bearing = relative_to(tr.pos, robot)
            alerts.append(dict(t=t - t0, track=tr.id, event=tr.event, x=float(tr.pos[0]),
                               y=float(tr.pos[1]), distance=dist, bearing=bearing,
                               n_points=int(tr.n_points)))
        confirmed = []
        for tr in det.confirmed_tracks():
            x, y = map(float, tr.pos)
            tracks.setdefault(tr.id, []).append((t - t0, x, y, tr.event))
            steps.setdefault(tr.id, []).append(
                (t, x, y, tr.last, tr.life == 'static', sensor_xy[0], sensor_xy[1], sensor_yaw))
            confirmed.append((tr.id, x, y, t - tr.last <= SEEN_S))
        frames.append((t - t0, confirmed))
    still = still_tracks(tracks)
    lives = [rows[-1][0] - rows[0][0] for rows in tracks.values()]
    return dict(alerts=alerts, tracks=tracks, still=still, robot=robot_path, frames=frames,
                steps=steps, no_tf=skipped[0],
                tilted=skipped[1], mean_track_s=float(np.mean(lives)) if lives else 0.0)


def still_tracks(tracks):
    """Track IDs that stayed within STILL_M of their first position for at least STILL_S."""
    out = []
    for tid, rows in tracks.items():
        xy = np.array([(x, y) for _, x, y, _ in rows])
        if (rows[-1][0] - rows[0][0] >= STILL_S
                and np.hypot(*(xy - xy[0]).T).max() <= STILL_M):
            out.append(tid)
    return out


def outside_view(x, y, radar_x, radar_y, radar_yaw, max_range, margin_deg=0.0):
    """True when a map point is outside the radar's field of view: farther than max_range,
    beyond FOV_HALF_DEG + margin_deg from the boresight (this includes behind the radar)."""
    dx, dy = x - radar_x, y - radar_y
    if math.hypot(dx, dy) > max_range:
        return True
    azimuth = (math.atan2(dy, dx) - radar_yaw + math.pi) % (2 * math.pi) - math.pi
    return abs(math.degrees(azimuth)) > FOV_HALF_DEG + margin_deg


def identity_metrics(run, max_range=MAP_MAX_RANGE_M):
    """Teleports and inherited IDs of a replayed run, over every reported track step.

    teleports   consecutive reports of one ID that jump more than TELEPORT_JUMP_M or imply more
                than TELEPORT_SPEED_MPS (positions are in the map, so the B2's own motion is out)
    jumps       the teleports that jump more than TELEPORT_JUMP_M: a track that went to someone
                else. The rest are fast steps of at most that far, centroid jitter of a measured
                person at 10 Hz (0.25 m per frame is already 2.5 m/s)
    inherited   a track took a measurement again after more than INHERIT_GAP_S without one, or
                while its previous position was outside the radar's view (|azimuth| > 60 degrees
                or beyond max_range, from the radar pose of that frame): a person who left and
                someone else who arrived carry one ID. A held (stopped) person who resumes
                within INHERIT_HOLD_M of the spot where they stopped is not counted.
    Returns dict(teleports, jumps, inherited).
    """
    teleports = jumps = inherited = 0
    for rows in run['steps'].values():
        for prev, cur in zip(rows, rows[1:]):
            dt = cur[0] - prev[0]
            jump = math.hypot(cur[1] - prev[1], cur[2] - prev[2])
            if jump > TELEPORT_JUMP_M:
                jumps += 1
            if jump > TELEPORT_JUMP_M or (dt > 0 and jump / dt > TELEPORT_SPEED_MPS):
                teleports += 1
            if cur[3] <= prev[3]:       # no new measurement in this frame
                continue
            if prev[4] and jump <= INHERIT_HOLD_M:
                continue
            if cur[3] - prev[3] > INHERIT_GAP_S or outside_view(
                    prev[1], prev[2], *cur[5:8], max_range):
                inherited += 1
    return dict(teleports=teleports, jumps=jumps, inherited=inherited)


def describe(params, base):
    changed = {k: v for k, v in params.items() if base.get(k) != v}
    return ', '.join(f'{k}={v}' for k, v in sorted(changed.items())) or 'field tuning'


def spot_positions(run, marks):
    """[(label, x, y)] in the map of the "spot X Y" marks, placed from the B2's first pose."""
    if not run['robot']:
        return []
    x0, y0, yaw0 = run['robot'][0]
    c, s = math.cos(yaw0), math.sin(yaw0)
    out = []
    for _, label in marks:
        kind, value = mark_command(label)
        if kind == 'spot':
            out.append((label, x0 + c * value[0] - s * value[1], y0 + s * value[0] + c * value[1]))
    return out


def render_svg(rec, run, title, marks=()):
    """Top-down map: robot path, each confirmed track's path, alerts, still tracks, floor marks."""
    spots = spot_positions(run, marks)
    layers = [np.array([r[:2] for r in run['robot']]).reshape(-1, 2)]
    layers += [np.array([(x, y) for _, x, y in spots]).reshape(-1, 2)]
    layers += [np.array([(x, y) for _, x, y, _ in rows]) for rows in run['tracks'].values()]
    layers += [np.array([[a['x'], a['y']] for a in run['alerts']]).reshape(-1, 2)]
    xy = np.vstack([layer for layer in layers if len(layer)] or [np.zeros((1, 2))])
    lo, hi = xy.min(axis=0) - 1.0, xy.max(axis=0) + 1.0
    width, height, pad = 900, 640, 50
    scale = min((width - 2 * pad) / (hi[0] - lo[0]), (height - 2 * pad - 60) / (hi[1] - lo[1]))

    def px(x, y):
        return pad + (x - lo[0]) * scale, height - pad - (y - lo[1]) * scale

    def poly(points, color, w, dash=''):
        pts = ' '.join('%.1f,%.1f' % px(x, y) for x, y in points)
        return (f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{w}" '
                f'stroke-linejoin="round"{dash}/>')

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}">', f'<rect width="{width}" height="{height}" '
             'fill="white"/>', '<g font-family="sans-serif" font-size="13" fill="#263238">',
             f'<text x="{pad}" y="24">{escape(title)}</text>']
    tick = max(1, math.ceil(max(hi - lo) / 10))
    for x in range(math.ceil(lo[0] / tick) * tick, math.floor(hi[0]) + 1, tick):
        a, b = px(x, lo[1])
        parts.append(f'<line x1="{a:.1f}" y1="{b:.1f}" x2="{a:.1f}" y2="{px(x, hi[1])[1]:.1f}" '
                     f'stroke="#e0e0e0"/><text x="{a - 4:.1f}" y="{b + 16:.1f}">{x}</text>')
    for y in range(math.ceil(lo[1] / tick) * tick, math.floor(hi[1]) + 1, tick):
        a, b = px(lo[0], y)
        parts.append(f'<line x1="{a:.1f}" y1="{b:.1f}" x2="{px(hi[0], y)[0]:.1f}" y2="{b:.1f}" '
                     f'stroke="#e0e0e0"/><text x="{a - 26:.1f}" y="{b + 4:.1f}">{y}</text>')
    if len(run['robot']) > 1:
        parts.append(poly([r[:2] for r in run['robot']], '#00838f', 3))
        a, b = px(*run['robot'][0][:2])
        parts.append(f'<text x="{a + 6:.1f}" y="{b + 16:.1f}" fill="#00838f">B2 start</text>')
    for tid, rows in run['tracks'].items():
        event = rows[-1][3] or 1
        color = '#9e9e9e' if tid in run['still'] else COLORS[(event - 1) % len(COLORS)]
        points = [(x, y) for _, x, y, _ in rows]
        if len(points) > 1:
            parts.append(poly(points, color, 2.5))
        a, b = px(*points[-1])
        label = f'{tid} (still)' if tid in run['still'] else tid
        parts.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="5" fill="{color}"/>'
                     f'<text x="{a + 8:.1f}" y="{b - 6:.1f}" fill="{color}">'
                     f'{escape(label)}</text>')
    for label, x, y in spots:
        a, b = px(x, y)
        parts.append(f'<rect x="{a - 6:.1f}" y="{b - 6:.1f}" width="12" height="12" fill="none" '
                     f'stroke="#5d4037" stroke-width="2"/><text x="{a + 9:.1f}" y="{b - 8:.1f}" '
                     f'fill="#5d4037">{escape(label)}</text>')
    for alert in run['alerts']:
        a, b = px(alert['x'], alert['y'])
        parts.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="7" fill="none" stroke="#d81b60" '
                     f'stroke-width="2"/><text x="{a + 9:.1f}" y="{b + 16:.1f}" fill="#d81b60">'
                     f'#{alert["event"]} {alert["t"]:.1f} s</text>')
    parts.append(f'<text x="{pad}" y="{height - 12}">Teal: B2 odometry · coloured: confirmed '
                 'track paths · pink rings: alerts (event, time) · grey: still tracks · '
                 'brown squares: floor marks · map frame, metres</text>')
    return '\n'.join([*parts, '</g></svg>']) + '\n'


def set_mount(rec, text, out=print):
    """Replace the recording's static base_link -> radar_link with "x y z yaw pitch roll"."""
    from b2_radar.common import RADAR_FRAME, make_tf
    from builtin_interfaces.msg import Time as TimeMsg
    try:
        x, y, z, yaw, pitch, roll = (float(v) for v in text.split())
    except ValueError:
        raise SystemExit('--mount needs 6 numbers: x y z yaw pitch roll')
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    quat = (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)   # x, y, z, w (ZYX)
    rec.buffer.set_transform_static(
        make_tf(TimeMsg(), 'base_link', RADAR_FRAME, (x, y, z), quat), 'mount override')
    out(f'   mount override: base_link -> {RADAR_FRAME} = {text}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bags', nargs='+')
    ap.add_argument('--topic', default='/radar/live_points')
    ap.add_argument('--params', default=PARAMS_YAML, help='detector yaml (default: field)')
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    ap.add_argument('--sweep', action='append', default=[], metavar='KEY=V1,V2')
    ap.add_argument('--pose-offset', type=float, default=0.0, metavar='S')
    ap.add_argument('--mount', metavar='"X Y Z YAW PITCH ROLL"',
                    help='replace the recorded base_link -> radar_link (metres, radians; the '
                         'RADAR_MOUNT order of run_remote_b2.sh)')
    ap.add_argument('--expect', type=int, help='people who walked in each recording')
    ap.add_argument('--csv')
    ap.add_argument('--svg')
    ap.add_argument('--truth', help='truth.yaml for every bag (default: <bag>/truth.yaml)')
    a = ap.parse_args()
    base = field_params(a.params)
    base.update(parse_overrides(a.set))
    sweeps = parse_sweeps(a.sweep)
    keys = [k for k, _ in sweeps]
    combos = list(itertools.product(*[v for _, v in sweeps])) or [()]
    rows = []
    for bag in a.bags:
        rec = Recording(bag, a.topic)
        truth = load_truth(a.truth or os.path.join(bag, 'truth.yaml'))
        if a.mount or truth['mount']:
            set_mount(rec, a.mount or truth['mount'])
        marks = truth_marks(rec, truth)
        expect = a.expect if a.expect is not None else truth['people']
        print(f'== {rec.name}: {len(rec.clouds)} clouds over {rec.duration:.1f} s; the live run '
              f'raised {len(rec.live_alerts)} alert(s)')
        if marks:
            print('   marks: ' + ', '.join(f'{t:.1f} s {label}' for t, label in marks))
        for i, combo in enumerate(combos):
            params = dict(base, **dict(zip(keys, combo)))
            run = replay(rec, params, a.pose_offset)
            n = len(run['alerts'])
            verdict = '' if expect is None else (' OK' if n == expect
                                                 else f' expected {expect}')
            scores = evaluate(run, marks, rec.duration, expect)
            print(f'  {describe(params, field_params(a.params))}: {n} alert(s), '
                  f'{len(run["still"])} still track(s), {len(run["tracks"])} track(s), '
                  f'mean track {run["mean_track_s"]:.1f} s{verdict}')
            if scores:
                print('     ' + format_scores(scores))
            if len(combos) == 1:
                for al in run['alerts']:
                    side = 'left' if al['bearing'] >= 0 else 'right'
                    print(f'     {al["t"]:6.1f} s  #{al["event"]} {al["track"]:<4} '
                          f'{al["distance"]:4.1f} m {abs(al["bearing"]):3.0f}° {side}  '
                          f'({al["x"]:.2f}, {al["y"]:.2f})  {al["n_points"]} pts')
                if run['still']:
                    print('     still tracks: ' + ', '.join(run['still']))
            if run['no_tf'] or run['tilted']:
                print(f'     skipped clouds: {run["no_tf"]} without TF, {run["tilted"]} tilted')
            rows.append(dict(bag=rec.name, **{k: params[k] for k in keys}, alerts=n,
                             still=len(run['still']), tracks=len(run['tracks']),
                             mean_track_s=round(run['mean_track_s'], 2), no_tf=run['no_tf'],
                             tilted=run['tilted'], pose_offset=a.pose_offset,
                             expected=expect if expect is not None else '',
                             **csv_scores(scores)))
            if a.svg and bag == a.bags[0] and i == 0:
                with open(a.svg, 'w') as f:
                    f.write(render_svg(rec, run, f'{rec.name} · '
                                       f'{describe(params, field_params(a.params))}', marks))
                print(f'     wrote {a.svg}')
    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f'wrote {a.csv}')


if __name__ == '__main__':
    main()
