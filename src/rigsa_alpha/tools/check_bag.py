#!/usr/bin/env python3
"""Quick check of a field recording, right after the scene, before everyone walks off.

    python3 src/rigsa_alpha/tools/check_bag.py [<bag>] [--expect N] [--no-cal]

Without <bag> it takes the newest folder in ~/rigsa_bags. Prints what the bag holds (radar
rate, pose, radar mount, marks), how the B2 moved, the field detector's replay against the marks
(tools/replay_walk.py), and, when the B2 walked and turned, the mount calibration
(tools/calibrate_mount.py). Ends with REDO lines for anything that makes the recording useless
for tuning, and NOTE lines for things to keep in mind. Offline: reads the bag, publishes nothing.
"""
import argparse
import glob
import math
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)

from calibrate_mount import (MIN_TURN_DEG, Data, calibrate, doppler_cost, fmt,   # noqa: E402
                             motion_summary, state_args, within, as_state)
from replay_walk import (Recording, evaluate, field_params, format_scores,   # noqa: E402
                         load_truth, mark_command, replay, stamp_ns, truth_marks)
from rigsa_alpha.detector_node import cloud_clutter_removal   # noqa: E402

MIN_RATE_HZ = 7.0      # radar normally 10 Hz
MIN_POSE_SHARE = 0.95  # clouds that must find a pose
MIN_MOVING_S = 5.0     # B2 moving long enough for the Doppler fit
BAGS = os.path.expanduser('~/rigsa_bags')


def newest_bag(root=BAGS):
    found = [os.path.dirname(p) for p in glob.glob(os.path.join(root, '*', 'metadata.yaml'))]
    if not found:
        raise SystemExit(f'no recordings in {root}')
    return max(found, key=os.path.getmtime)


def check(bag, expect=None, cal=True, out=print):
    """Prints the report; returns (redo, notes) lists of strings."""
    redo, notes = [], []
    rec = Recording(bag)
    truth = load_truth(os.path.join(bag, 'truth.yaml'))
    marks = truth_marks(rec, truth)
    expect = expect if expect is not None else truth['people']
    n = len(rec.clouds)
    rate = (n - 1) / rec.duration if rec.duration > 0 else 0.0
    out(f'== {rec.name}: {rec.duration:.1f} s, {n} radar clouds ({rate:.1f} Hz)')
    if n < 10:
        redo.append('almost no radar: is the pc4 radar running and the relay up?')
        return redo, notes
    if rate < MIN_RATE_HZ:
        notes.append(f'radar at {rate:.1f} Hz (normally 10): clouds lost on the way')
    gaps = np.diff([stamp_ns(c.header.stamp) for c in rec.clouds]) * 1e-9
    if len(gaps) and gaps.max() > 1.0:
        notes.append(f'radar gap of {gaps.max():.1f} s')
    tags = Counter(map(cloud_clutter_removal, rec.clouds))
    out(f'   hardware clutter removal: {tags[1.0]} on, {tags[0.0]} off, '
        f'{tags[0.5]} switching, {tags[None]} untagged/empty clouds')

    data = Data(rec)
    pose_share = float(data._lookup(0.0)[1].mean())
    out(f'   pose for {100 * pose_share:.0f} % of clouds; radar mount in bag: '
        + ('none' if data.bag_mount is None else
           ' '.join('%.3f' % (v + 0.0) for v in data.bag_mount)))
    if pose_share < MIN_POSE_SHARE:
        redo.append(f'only {100 * pose_share:.0f} % of clouds have a pose: was /tf recorded and '
                    'the pose tap running?')
    if data.bag_mount is None:
        redo.append('no base_link -> radar_link: RADAR_MOUNT not set or /tf_static not '
                    'recorded (the detector dropped every cloud)')

    people = [label for _, label in marks if mark_command(label)[0] == 'people']
    out('   marks: ' + (', '.join(f'{t:.1f} s {label}' for t, label in marks) or 'none'))
    if not marks:
        notes.append('no /scene_mark marks: the replay can only count alerts '
                     '(add them to truth.yaml from scene_marks.log)')
    elif not people:
        notes.append('marks but no people count (type 0, 1, 2 ...): no coverage or false alerts')
    if expect is None:
        notes.append('number of people unknown: pass --expect N or put "people: N" in '
                     'truth.yaml')

    moving, turned = motion_summary([data]) if data.valid.any() else (0.0, 0.0)
    out(f'   B2 moving {moving:.1f} s, turned {turned:.0f}° in total')

    if data.bag_mount is not None and pose_share > 0:
        run = replay(rec, field_params())
        alerts = len(run['alerts'])
        verdict = '' if expect is None else (' OK' if alerts == expect else f' expected {expect}')
        out(f'   replay: {alerts} alert(s){verdict}, {len(run["tracks"])} track(s), '
            f'{len(run["still"])} still')
        for al in run['alerts']:
            side = 'left' if al['bearing'] >= 0 else 'right'
            out(f'     {al["t"]:6.1f} s  #{al["event"]} {al["track"]:<4} {al["distance"]:4.1f} m '
                f'{abs(al["bearing"]):3.0f}° {side}')
        if len(rec.live_alerts) != alerts:
            notes.append(f'live run raised {len(rec.live_alerts)} alert(s), replay {alerts}: '
                         'live lost clouds or ran other settings')
        scores = evaluate(run, marks, rec.duration, expect)
        if scores:
            out('     ' + format_scores(scores))
            for k, c in enumerate(scores['confirm_s']):
                if c is None:
                    notes.append(f'arrival {k + 1} was never tracked')

    if not cal:
        return redo, notes
    if data.bag_mount is None or moving < MIN_MOVING_S:
        out(f'   calibration: skipped (needs a mount in the bag and {MIN_MOVING_S:.0f} s of '
            'walking)')
        return redo, notes
    start = as_state(data.bag_mount, 0.0)
    cost = doppler_cost([data], *state_args(start))
    if cost is None:
        out('   calibration: skipped (no usable radar returns while walking; '
            'walk with hardware clutter removal off)')
        return redo, notes
    state, curves, _, _, fitted = calibrate([data], data.bag_mount, turned=turned)
    before = math.sqrt(cost)
    after = math.sqrt(doppler_cost([data], *state_args(state)))
    out(f'   calibration: Doppler residual {before:.3f} -> {after:.3f} m/s')
    for name in ('offset', 'yaw', 'pitch', 'x', 'y'):
        lo, hi, edge = within(curves[name])
        out(f'     {name:7} {fmt(name, start[name]):>9} -> {fmt(name, state[name]):>9}   '
            + ('not constrained here' if edge else f'{fmt(name, lo)} .. {fmt(name, hi)}')
            + f'   ({fitted[name]})')
    if turned < MIN_TURN_DEG:
        notes.append(f'B2 turned only {turned:.0f}°: x/y and the wall-map timing need turns '
                     f'(>= {MIN_TURN_DEG}°) for calibration')
    if abs(math.degrees(state['yaw'] - start['yaw'])) > 3 and not within(curves['yaw'])[2]:
        notes.append('mount yaw looks off by %.1f°: replay with the calibrated RADAR_MOUNT'
                     % math.degrees(state['yaw'] - start['yaw']))
    out('     RADAR_MOUNT="%s"   --pose-offset %.2f'
        % (' '.join('%.3f' % (state[k] + 0.0) for k in ('x', 'y', 'z', 'yaw', 'pitch', 'roll')),
           state['offset']))
    return redo, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bag', nargs='?')
    ap.add_argument('--expect', type=int, help='people who walked in the recording')
    ap.add_argument('--no-cal', action='store_true', help='skip the mount calibration')
    a = ap.parse_args()
    redo, notes = check(a.bag or newest_bag(), a.expect, cal=not a.no_cal)
    for line in redo:
        print('REDO  ' + line)
    for line in notes:
        print('NOTE  ' + line)
    if not redo:
        print('OK    usable for tuning' + (' (see notes)' if notes else ''))
    sys.exit(1 if redo else 0)


if __name__ == '__main__':
    main()
