#!/usr/bin/env python3
"""Score the real-B2 detector on every field recording and the room recordings, in one table.

    python3 src/rigsa_alpha/tools/score_field.py [--slices ~/rigsa_bags/slices] [--rooms bags]
        [--set key=value ...] [--sweep key=v1,v2,... ...] [--pose-offset S[,S,...]]
        [--csv scores.csv] [--baseline old.csv]

Field: every rosbag2 folder under --slices that holds /radar/live_points, replayed as
tools/replay_walk.py does with the field tuning of real_b2.launch.py; its truth.yaml gives the
people, extra marks and, for recordings made with a wrong mount, the corrected mount.
Rooms: the standing-radar room recordings (repo bags/) through tools/replay_room.py with the same
tuning minus the field-only clutter checks and height override, scored against the people in
each (ROOM_PEOPLE): one alert per person. The room recordings guard against regressions when
tuning on the field recordings.

One combination prints a row per recording; --sweep / several --pose-offset values print one
summary line per combination. Columns:
  alerts    alerts raised (people: different people in the recording, from truth.yaml)
  false     alerts raised while the marks say nobody is in view
  extra     different confirmed IDs while people were in view, minus people
  coverage  share of the marked people tracked, averaged across frames with people in view
  seen      coverage counting only confirmed tracks hit in the last 0.5 s
  ghosts    frames with too many tracks
  still     confirmed tracks that never moved (furniture, walls)
  teleports reported track steps that jump > 1.5 m or imply > 2.5 m/s in the map
  jumps     the teleports that jump > 1.5 m (the rest is centroid jitter of a measured person)
  inherited tracks that took a measurement again after > 1 s without one or while outside the
            radar's view (see replay_walk.identity_metrics): one ID for two people
Summary: false and extra summed, coverage and seen averaged over recordings with people in view,
alerts over people summed where people is known, rooms with one alert per person.
--csv writes one row per recording and combination; --baseline marks changes against an earlier
--csv of a single combination (missing values are shown as "-").
"""
import argparse
import csv
import glob
import itertools
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)

from replay_room import load_params, replay as replay_room   # noqa: E402
from replay_walk import (  # noqa: E402
    MAP_MAX_RANGE_M, PARAMS_YAML, Recording, evaluate, field_params, identity_metrics,
    load_truth, parse_overrides, parse_sweeps, replay, set_mount, truth_marks)
from rigsa_alpha.detection import REAL_RADAR_TRACKING   # noqa: E402

ROOMS = os.path.normpath(os.path.join(HERE, '..', '..', '..', 'bags'))
# People in each room recording.
ROOM_PEOPLE = {'s1_empty': 0, 's1_empty_room': 0, 's2_one': 1, 's2_one_walking': 1,
               's3_two_side': 2, 's3_walk_stand_walk': 1, 's4_two_cross': 2,
               's5_two_close_partial': 2, 's6_three': 3, 's7_four': 4}
MOVING_ONLY = ('static_doppler', 'height_band', 'doppler_check_m')
COLUMNS = ('people', 'alerts', 'false', 'extra', 'coverage', 'seen', 'ghosts', 'still',
           'teleports', 'jumps', 'inherited')
PERCENT_COLUMNS = ('coverage', 'seen', 'ghosts')


def topics_of(bag):
    with open(os.path.join(bag, 'metadata.yaml')) as f:
        info = yaml.safe_load(f)['rosbag2_bagfile_information']
    return {t['topic_metadata']['name'] for t in info['topics_with_message_count']}


def slice_paths(root):
    """Field bag folders, excluding raw recordings without radar clouds."""
    for meta in sorted(glob.glob(os.path.join(root, '*', 'metadata.yaml'))):
        bag = os.path.dirname(meta)
        if '/radar/live_points' in topics_of(bag):
            yield bag


def load_slice(bag, quiet=False):
    rec = Recording(bag)
    truth = load_truth(os.path.join(bag, 'truth.yaml'))
    if truth['mount']:
        set_mount(rec, truth['mount'], out=(lambda _: None) if quiet else print)
    return rec, truth_marks(rec, truth), truth['people']


def load_slices(root, quiet=False):
    """[(Recording, marks, people)] of the field recordings under root, mount corrected."""
    return [load_slice(bag, quiet) for bag in slice_paths(root)]


def score_slice(rec, marks, people, params, pose_offset):
    return score_run(rec, marks, people, replay(rec, params, pose_offset),
                     params.get('max_range') or MAP_MAX_RANGE_M)


def score_run(rec, marks, people, run, max_range=MAP_MAX_RANGE_M):
    """Score an already replayed run against the field labels."""
    if people == 0 and not any(label.startswith('people ') for _, label in marks):
        marks = [(0.0, 'people 0')] + marks    # nobody in the recording: every alert is false
    sc = evaluate(run, marks, rec.duration, people)
    # extra IDs only mean something where the marks put people in view
    extra = sc.get('extra_ids') if sc.get('coverage') is not None else None
    return dict(name=rec.name, kind='field', people=people, alerts=len(run['alerts']),
                false=sc.get('false_alerts'), extra=extra,
                coverage=sc.get('coverage'), seen=sc.get('seen'), ghosts=sc.get('ghosts'),
                still=len(run['still']), **identity_metrics(run, max_range))


def room_params(params, params_yaml=PARAMS_YAML):
    """Room-recording tuning for the same settings: tracking + room yaml + the field options
    and overrides that apply to a standing radar."""
    out = dict(REAL_RADAR_TRACKING)
    out.update(load_params(params_yaml))
    out.update({k: v for k, v in params.items() if k not in MOVING_ONLY})
    return out


def score_rooms(root, params):
    rows = []
    for name, people in ROOM_PEOPLE.items():
        path = os.path.join(root, name)
        if not os.path.isdir(path):
            continue
        alerts, _ = replay_room(path, room_params(params))
        rows.append(dict(name=name, kind='room', people=people, alerts=len(alerts)))
    return rows


def score_room_cr_proxy(root, params):
    """Feed historical CR-on clouds to the field detector on a fixed, level antenna."""
    rows = []
    reference_params = dict(REAL_RADAR_TRACKING, **load_params(PARAMS_YAML))
    for name, people in ROOM_PEOPLE.items():
        path = os.path.join(root, name)
        if not os.path.isdir(path):
            continue
        reference, _ = replay_room(path, reference_params)
        alerts, _ = replay_room(path, params, use_room_mask=False)
        rows.append((name, people, len(reference), len(alerts)))
    return rows


def print_room_cr_proxy(rows):
    for name, people, room, field in rows:
        print(f'{name:26} people {people}, room tuning {room}, field CR-on {field}')
    n = len(rows)
    room_ok = sum(room == people for _, people, room, _ in rows)
    field_ok = sum(field == people for _, people, _, field in rows)
    print(f'rooms one alert per person: room tuning {room_ok}/{n}, field CR-on {field_ok}/{n}')


def summarize(rows):
    field = [r for r in rows if r['kind'] == 'field']
    rooms = [r for r in rows if r['kind'] == 'room']
    rates = {}
    for key in ('coverage', 'seen'):
        values = [r[key] for r in field if r[key] is not None]
        rates[key] = float(np.mean(values)) if values else None
    known = [r for r in field if r['people'] is not None]
    return dict(false=sum(r['false'] or 0 for r in field),
                extra=sum(r['extra'] or 0 for r in field),
                **rates,
                teleports=sum(r['teleports'] for r in field),
                jumps=sum(r['jumps'] for r in field),
                inherited=sum(r['inherited'] for r in field),
                alerts=sum(r['alerts'] for r in known), people=sum(r['people'] for r in known),
                rooms_ok=sum(r['alerts'] == r['people'] for r in rooms), rooms=len(rooms))


def fmt(key, v):
    if v is None:
        return '-'
    if key in PERCENT_COLUMNS:
        return f'{100 * v:.0f} %'
    if key == 'extra':
        return f'{v:+d}'
    return str(v)


def summary_line(s):
    return (f'false {s["false"]}, extra IDs {s["extra"]:+d}, '
            f'coverage {fmt("coverage", s["coverage"])}, '
            f'alerts {s["alerts"]} for {s["people"]} people, '
            f'rooms {s["rooms_ok"]}/{s["rooms"]} one alert per person, '
            f'seen {fmt("seen", s["seen"])}, '
            f'teleports {s["teleports"]} ({s["jumps"]} over 1.5 m), '
            f'inherited IDs {s["inherited"]}')


def print_table(rows, baseline):
    width = 15 if baseline else 10      # room for "61 % (93 %)"
    print(f'{"recording":26}' + ''.join(f'{c:>{width}}' for c in COLUMNS))
    for r in rows:
        if r['kind'] != 'field':
            continue
        old = baseline.get(r['name'], {})
        cells = []
        for c in COLUMNS:
            cell = fmt(c, r[c])
            was = fmt(c, parse_csv_value(c, old.get(c, ''))) if old else cell
            if was != cell:
                cell += f' ({was})'
            cells.append(f'{cell:>{width}}')
        print(f'{r["name"]:26}' + ''.join(cells))
    rooms = [r for r in rows if r['kind'] == 'room']
    if rooms:
        print('rooms: ' + ', '.join(
            f'{r["name"]} {r["alerts"]}' + ('' if r['alerts'] == r['people']
                                            else f' (people {r["people"]})') for r in rooms))


def csv_value(key, v):
    if v is None:
        return ''
    return str(round(v, 3)) if key in PERCENT_COLUMNS else str(v)


def parse_csv_value(key, text):
    if text == '':
        return None
    return float(text) if key in PERCENT_COLUMNS else int(text)


def read_baseline(path):
    if not path:
        return {}
    with open(path, newline='') as f:
        out = {}
        for row in csv.DictReader(f):
            out.setdefault(row['name'], row)     # first combination of each recording
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group()
    source.add_argument('--slices', default=os.path.expanduser('~/rigsa_bags/slices'))
    source.add_argument('--bag', help='score only this field bag')
    ap.add_argument('--rooms', default=ROOMS, help='room recordings (repo bags/); "" = skip')
    ap.add_argument('--room-cr-proxy', action='store_true',
                    help='score only historical room bags as fixed CR-on field input')
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    ap.add_argument('--sweep', action='append', default=[], metavar='KEY=V1,V2')
    ap.add_argument('--pose-offset', default='0', metavar='S[,S...]',
                    help='look the pose up S seconds later (negative: earlier)')
    ap.add_argument('--csv')
    ap.add_argument('--baseline', help='--csv of an earlier run to compare against')
    a = ap.parse_args()
    base = field_params()
    base.update(parse_overrides(a.set))
    if a.room_cr_proxy:
        print_room_cr_proxy(score_room_cr_proxy(a.rooms, base))
        return
    sweeps = parse_sweeps(a.sweep)
    offsets = [float(v) for v in a.pose_offset.split(',') if v]
    combos = [(dict(zip([k for k, _ in sweeps], c)), off)
              for c in itertools.product(*[v for _, v in sweeps]) for off in offsets]
    quiet = len(combos) > 1
    slices = [load_slice(a.bag, quiet)] if a.bag else load_slices(a.slices, quiet)
    if not slices:
        raise SystemExit(f'no field recordings with /radar/live_points under {a.slices}')
    baseline = read_baseline(a.baseline)
    out = []
    for over, off in combos:
        params = dict(base, **over)
        rows = [score_slice(rec, marks, people, params, off) for rec, marks, people in slices]
        rows += score_rooms(a.rooms, params) if a.rooms else []
        label = ', '.join([f'{k}={v}' for k, v in over.items()]
                          + ([f'pose_offset={off}'] if off else [])) or 'field tuning'
        if len(combos) == 1:
            print_table(rows, baseline)
            print(f'{label}: {summary_line(summarize(rows))}')
        else:
            print(f'{label:45} {summary_line(summarize(rows))}')
        out += [dict(label=label, kind=r['kind'], name=r['name'],
                     **{c: csv_value(c, r.get(c)) for c in COLUMNS}) for r in rows]
    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(out[0]))
            writer.writeheader()
            writer.writerows(out)
        print(f'wrote {a.csv}')


if __name__ == '__main__':
    main()
