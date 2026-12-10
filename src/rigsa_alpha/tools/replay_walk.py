#!/usr/bin/env python3
"""Replay operator recordings of the walking B2 through the real-B2 detector, offline.

Record on the operator machine while real_b2.launch.py runs:

    ros2 bag record -o ~/rigsa_bags/walk_<when> /radar/live_points /tf /tf_static /tracks /alerts

Then, with Humble and the workspace sourced:

    python3 src/rigsa_alpha/tools/replay_walk.py <bag> [<bag> ...] [--expect N]
        [--set key=value ...] [--sweep key=v1,v2,... ...] [--pose-offset S]
        [--csv runs.csv] [--svg walk.svg]

Each cloud is placed with the recording's own TF at its stamp, as detector_node does live, with the
field tuning of real_b2.launch.py (REAL_RADAR_TRACKING + params/room_improved.yaml +
static_doppler, no map, no wall mask). A run therefore shows what the field launch reports.
  --set       detector parameter overrides (any detector_node parameter)
  --sweep     every combination of the listed values, one result row per run
  --pose-offset  look the pose up S seconds later (negative: earlier), to probe radar/pose timing
  --expect    number of different people who walked in each recording; other alert counts are
              marked
  --csv       one row per bag and run; --svg  map of the first run of the first bag
"Still tracks" are confirmed tracks that stayed within STILL_M for at least STILL_S: likely
furniture or walls rather than people.
"""
import argparse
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
from rigsa_alpha.detection import (REAL_B2_STATIC_DOPPLER, REAL_RADAR_TRACKING,   # noqa: E402
                                   Detector)
from rigsa_alpha.detector_node import (DEFAULT_TUNING, cloud_in_map, radar_velocity,   # noqa: E402
                                       relative_to)
from replay_room import load_params   # noqa: E402

PARAMS_YAML = os.path.join(HERE, '..', 'params', 'room_improved.yaml')
STILL_M, STILL_S = 0.6, 3.0
COLORS = ('#0072b2', '#009e73', '#cc79a7', '#e69f00', '#56b4e9', '#6b5b95')


def field_params(params_yaml=PARAMS_YAML):
    """Detector tuning of real_b2.launch.py."""
    params = dict(REAL_RADAR_TRACKING)
    params.update(load_params(params_yaml))
    params['static_doppler'] = REAL_B2_STATIC_DOPPLER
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
        wanted = [t for t in (topic, '/tf', '/tf_static', '/alerts') if t in types]
        reader.set_filter(rosbag2_py.StorageFilter(topics=wanted))
        msgs = {t: [] for t in wanted}
        while reader.has_next():
            name, data, _ = reader.read_next()
            msgs[name].append(deserialize_message(data, get_message(types[name])))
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
        self.live_alerts = []
        for m in msgs.get('/alerts', []):
            try:
                self.live_alerts.append(json.loads(m.data))
            except ValueError:
                pass


def replay(rec, params, pose_offset=0.0):
    """Run the detector over a recording; returns a dict of alerts, tracks and counts."""
    from rclpy.time import Time
    from tf2_ros import TransformException
    det = Detector(None, **params)
    offset_ns = round(pose_offset * 1e9)
    t0 = stamp_ns(rec.clouds[0].header.stamp) * 1e-9 if rec.clouds else 0.0
    alerts, tracks, robot_path = [], {}, []
    no_tf = tilted = 0
    for msg in rec.clouds:
        frame = msg.header.frame_id
        when = Time(nanoseconds=stamp_ns(msg.header.stamp) + offset_ns)
        try:
            tf_radar = rec.buffer.lookup_transform('map', frame, when)
            tf_robot = rec.buffer.lookup_transform('map', 'base_link', when).transform
        except TransformException:
            no_tf += 1
            continue
        pts, T = cloud_in_map(msg, tf_radar.transform)
        if pts is None:
            tilted += 1
            continue
        vel = radar_velocity(rec.buffer, frame, when) if params.get('static_doppler') else None
        t = stamp_ns(msg.header.stamp) * 1e-9
        robot = (tf_robot.translation.x, tf_robot.translation.y, quat_to_yaw(tf_robot.rotation))
        robot_path.append(robot)
        for tr in det.update(pts, t, sensor_xy=T[:2, 3], sensor_vel=vel):
            dist, bearing = relative_to(tr.pos, robot)
            alerts.append(dict(t=t - t0, track=tr.id, event=tr.event, x=float(tr.pos[0]),
                               y=float(tr.pos[1]), distance=dist, bearing=bearing,
                               n_points=int(tr.n_points)))
        for tr in det.confirmed_tracks():
            tracks.setdefault(tr.id, []).append((t - t0, float(tr.pos[0]), float(tr.pos[1]),
                                                 tr.event))
    still = still_tracks(tracks)
    lives = [rows[-1][0] - rows[0][0] for rows in tracks.values()]
    return dict(alerts=alerts, tracks=tracks, still=still, robot=robot_path, no_tf=no_tf,
                tilted=tilted, mean_track_s=float(np.mean(lives)) if lives else 0.0)


def still_tracks(tracks):
    """Track IDs that stayed within STILL_M of their first position for at least STILL_S."""
    out = []
    for tid, rows in tracks.items():
        xy = np.array([(x, y) for _, x, y, _ in rows])
        if (rows[-1][0] - rows[0][0] >= STILL_S
                and np.hypot(*(xy - xy[0]).T).max() <= STILL_M):
            out.append(tid)
    return out


def describe(params, base):
    changed = {k: v for k, v in params.items() if base.get(k) != v}
    return ', '.join(f'{k}={v}' for k, v in sorted(changed.items())) or 'field tuning'


def render_svg(rec, run, title):
    """Top-down map: robot path, each confirmed track's path, alerts, still tracks."""
    layers = [np.array([r[:2] for r in run['robot']]).reshape(-1, 2)]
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
    for alert in run['alerts']:
        a, b = px(alert['x'], alert['y'])
        parts.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="7" fill="none" stroke="#d81b60" '
                     f'stroke-width="2"/><text x="{a + 9:.1f}" y="{b + 16:.1f}" fill="#d81b60">'
                     f'#{alert["event"]} {alert["t"]:.1f} s</text>')
    parts.append(f'<text x="{pad}" y="{height - 12}">Teal: B2 odometry · coloured: confirmed '
                 'track paths · pink rings: alerts (event, time) · grey: still tracks · '
                 'map frame, metres</text>')
    return '\n'.join([*parts, '</g></svg>']) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bags', nargs='+')
    ap.add_argument('--topic', default='/radar/live_points')
    ap.add_argument('--params', default=PARAMS_YAML, help='detector yaml (default: field)')
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    ap.add_argument('--sweep', action='append', default=[], metavar='KEY=V1,V2')
    ap.add_argument('--pose-offset', type=float, default=0.0, metavar='S')
    ap.add_argument('--expect', type=int, help='people who walked in each recording')
    ap.add_argument('--csv')
    ap.add_argument('--svg')
    a = ap.parse_args()
    base = field_params(a.params)
    base.update(parse_overrides(a.set))
    sweeps = parse_sweeps(a.sweep)
    keys = [k for k, _ in sweeps]
    combos = list(itertools.product(*[v for _, v in sweeps])) or [()]
    rows = []
    for bag in a.bags:
        rec = Recording(bag, a.topic)
        print(f'== {rec.name}: {len(rec.clouds)} clouds over {rec.duration:.1f} s; the live run '
              f'raised {len(rec.live_alerts)} alert(s)')
        for i, combo in enumerate(combos):
            params = dict(base, **dict(zip(keys, combo)))
            run = replay(rec, params, a.pose_offset)
            n = len(run['alerts'])
            verdict = '' if a.expect is None else (' OK' if n == a.expect
                                                   else f' expected {a.expect}')
            print(f'  {describe(params, field_params(a.params))}: {n} alert(s), '
                  f'{len(run["still"])} still track(s), {len(run["tracks"])} track(s), '
                  f'mean track {run["mean_track_s"]:.1f} s{verdict}')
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
                             expected=a.expect if a.expect is not None else ''))
            if a.svg and bag == a.bags[0] and i == 0:
                with open(a.svg, 'w') as f:
                    f.write(render_svg(rec, run, f'{rec.name} · '
                                       f'{describe(params, field_params(a.params))}'))
                print(f'     wrote {a.svg}')
    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f'wrote {a.csv}')


if __name__ == '__main__':
    main()
