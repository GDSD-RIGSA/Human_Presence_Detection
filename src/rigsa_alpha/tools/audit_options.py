#!/usr/bin/env python3
"""Audit real-B2 defaults and opt-ins against labelled field bags and the room recordings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from inspect import signature
import math
import os

# score_field sets up the repository import paths for the replay and detector modules.
from score_field import (MOVING_ONLY, ROOM_PEOPLE, ROOMS, load_slice, score_rooms, score_run,
                         slice_paths, summarize, summary_line)
from replay_walk import field_params, mark_command, replay_many
from rigsa_alpha.detection import REAL_B2_FIELD, Detector

OPT_INS = (
    {'kf_max_jump_m': 2.5},
    {'parked_echo_filter': True},
    {'kf_doppler_update': 0.3},
    {'report_doppler_sigma': 0.5},
    {'ego_doppler_fit': True},
    {'id_merge_angle_doppler': 0.25, 'id_merge_strength': 1.4},
    {'ghost_behind_doppler': 0.45},
    {'fresh_confirm': True},
)
METRICS = ('alerts', 'extra', 'false', 'coverage', 'seen')
RATES = ('coverage', 'seen')
PERSON_TIME_S = 3.0
PERSON_DISTANCE_M = 1.5
ARRIVAL_TIME_S = 10.0
SEEN_GUARD_PP = 5.0


def audit_variants(base):
    defaults = signature(Detector).parameters
    return [('default', {key: defaults[key].default})
            for key in REAL_B2_FIELD if base[key] != defaults[key].default] + [
                ('opt-in', overrides) for overrides in OPT_INS]


def match_people(candidates):
    """One alert ID per person, favouring the best match without blocking another person."""
    by_person = {person: sorted(hits, key=hits.get) for person, hits in candidates.items() if hits}
    owners = {}

    def assign(person, visited):
        for track in by_person[person]:
            if track in visited:
                continue
            visited.add(track)
            if track not in owners or assign(owners[track], visited):
                owners[track] = person
                return True
        return False

    for person in sorted(by_person, key=lambda p: candidates[p][by_person[p][0]]):
        assign(person, set())
    return set(owners.values())


def named_checks(marks):
    checks = {}
    for t, label in marks:
        words = label.split()
        if len(words) == 4 and words[0] == 'person':
            name, x, y = words[1:]
            checks.setdefault(name, []).append((t, float(x), float(y)))
    return checks


def named_candidates(run, checks):
    candidates = {name: {} for name in checks}
    if not run['robot']:
        return candidates
    x0, y0, yaw0 = run['robot'][0]
    c, s = math.cos(yaw0), math.sin(yaw0)
    for person, points in checks.items():
        hits = candidates[person]
        for t, x, y in points:
            mx, my = x0 + c * x - s * y, y0 + s * x + c * y
            for alert in run['alerts']:
                dt = abs(t - alert['t']) / PERSON_TIME_S
                if dt > 1:
                    continue
                distance = math.hypot(alert['x'] - mx, alert['y'] - my) / PERSON_DISTANCE_M
                if distance <= 1:
                    score = dt * dt + distance * distance
                    track = alert['track']
                    if track not in hits or score < hits[track]:
                        hits[track] = score
    return candidates


def arrival_candidates(run, marks):
    """Legacy people-count marks: check initial arrivals, not returns or repeated counts."""
    changes = []
    for t, label in marks:
        kind, n = mark_command(label)
        if kind == 'people' and (not changes or changes[-1][1] != n):
            changes.append((t, n))
    # The first mark establishes who was already in view; it is not an arrival.
    candidates = {}
    if not changes:
        return candidates
    peak = changes[0][1]
    for i, (start, n) in enumerate(changes[1:], 1):
        if n <= peak:
            continue
        end = start + ARRIVAL_TIME_S
        if i + 1 < len(changes):
            end = min(end, changes[i + 1][0])
        tracks = {a['track']: a['t'] - start for a in run['alerts'] if start <= a['t'] < end}
        for slot in range(peak + 1, n + 1):
            candidates[f'arrival {slot} at {start:.1f}s'] = tracks
        peak = n
    return candidates


def score_recording(job):
    path, offset, variants = job
    rec, marks, people = load_slice(path, quiet=True)
    checks = named_checks(marks)
    rows = []
    for run in replay_many(rec, variants, offset):
        row = score_run(rec, marks, people, run)
        candidates = named_candidates(run, checks) if checks else arrival_candidates(run, marks)
        row['checks'] = len(candidates)
        row['matched'] = match_people(candidates)
        rows.append(row)
    return rows


def score_room_variant(job):
    path, params = job
    return score_rooms(path, params) if path else []


def run_scores(paths, offsets, room_path, base, variants, jobs):
    overrides = [{}] + [over for _, over in variants]
    configs = [dict(base, **over) for over in overrides]
    field_jobs = [(path, offset, configs) for offset in offsets for path in paths]
    # The room replay drops field-only options. Do not replay unchanged room settings.
    room_keys = [tuple((k, v) for k, v in over.items() if k not in MOVING_ONLY)
                 for over in overrides]
    unique_keys = list(dict.fromkeys(room_keys))
    room_jobs = [(room_path, dict(base, **dict(key))) for key in unique_keys]

    def collect(map_jobs):
        field = map_jobs(score_recording, field_jobs)
        rooms = map_jobs(score_room_variant, room_jobs)
        room_results = dict(zip(unique_keys, rooms))
        return list(field), [room_results[key] for key in room_keys]

    if jobs == 1:
        return collect(map)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return collect(pool.map)


def audit_verdict(kind, delta, lost, gained, rooms, baseline_rooms_ok, checked_people):
    """Losses and room regressions take priority over aggregate improvements."""
    rooms_ok, rooms_total = rooms
    if kind == 'opt-in':
        promote = (checked_people and not lost and rooms_ok == rooms_total == len(ROOM_PEOPLE)
                   and delta['alerts'] < 0 and delta['false'] <= 0 and delta['extra'] <= 0)
        return 'try promoting' if promote else 'keep off'
    if lost or rooms_ok < baseline_rooms_ok:
        return 'default helps'
    if gained or rooms_ok > baseline_rooms_ok:
        return 'default hurts'
    if delta['false']:
        return 'default helps' if delta['false'] > 0 else 'default hurts'
    seen = delta['seen']
    if seen is not None and seen <= -SEEN_GUARD_PP:
        return 'default helps'  # seen gains may come from fresh nuisance tracks
    for key in ('extra', 'alerts', 'seen', 'coverage'):
        change = delta[key]
        if change:
            helps = change < 0 if key in RATES else change > 0
            return 'default helps' if helps else 'default hurts'
    return 'no effect'


def compare(base_rows, rows, baseline, summary, kind):
    delta = {}
    for key in METRICS:
        old, new = baseline[key], summary[key]
        if old is None or new is None:
            delta[key] = None
        else:
            delta[key] = round(100 * (new - old), 1) if key in RATES else new - old
    lost, gained = [], []
    for old, new in zip(base_rows, rows):
        name = old['name']
        lost.extend(f'{name} ({who})' for who in sorted(old['matched'] - new['matched']))
        gained.extend(f'{name} ({who})' for who in sorted(new['matched'] - old['matched']))
    verdict = audit_verdict(kind, delta, lost, gained, (summary['rooms_ok'], summary['rooms']),
                            baseline['rooms_ok'], any(r['matched'] for r in base_rows))
    return delta, lost, gained, verdict


def print_audit(offset, variants, recordings, rooms):
    base_rows, *trials = zip(*recordings)
    baseline = summarize(list(base_rows) + rooms[0])
    print(f'\nPose offset {offset:g} s | defaults: {summary_line(baseline)}')
    checks = sum(row['checks'] for row in base_rows)
    hits = sum(len(row['matched']) for row in base_rows)
    unchecked = ', '.join(r['name'] for r in base_rows if not r['checks']) or 'none'
    print(f'Baseline matches {hits}/{checks} person checks; no checks on: {unchecked}')
    print(f'{"variant":50} {"dAlerts":>7} {"dIDs":>5} {"dFalse":>6} '
          f'{"dCov pp":>7} {"dSeen pp":>8} {"rooms":>5}  {"verdict":15}  person flags')
    for (kind, over), rows, room in zip(variants, trials, rooms[1:]):
        summary = summarize(list(rows) + room)
        delta, lost, gained, verdict = compare(base_rows, rows, baseline, summary, kind)
        label = ', '.join(f'{key}={str(value).lower()}' for key, value in over.items())
        room_count = f'{summary["rooms_ok"]}/{summary["rooms"]}'
        values = [('-' if delta[k] is None else
                   f'{delta[k] or 0:+.1f}' if k in RATES else f'{delta[k]:+d}') for k in METRICS]
        flags = '; '.join([f'- {who}' for who in lost] + [f'+ {who}' for who in gained]) or '-'
        print(f'{label:50} {values[0]:>7} {values[1]:>5} {values[2]:>6} {values[3]:>7} '
              f'{values[4]:>8} {room_count:>5}  {verdict:15}  {flags}')
        yield dict(pose_offset=offset, variant=label, kind=kind, delta_alerts=delta['alerts'],
                   delta_extra_ids=delta['extra'], delta_false=delta['false'],
                   delta_coverage_pp=delta['coverage'], delta_seen_pp=delta['seen'],
                   rooms_ok=summary['rooms_ok'], rooms=summary['rooms'],
                   lost_people='; '.join(lost), gained_people='; '.join(gained), verdict=verdict)


def pose_offsets(text):
    try:
        offsets = [float(value) for value in text.split(',')]
        if all(math.isfinite(offset) for offset in offsets):
            return offsets
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('expected comma-separated pose offsets in seconds')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--slices', default=os.path.expanduser('~/rigsa_bags/slices'))
    ap.add_argument('--rooms', default=ROOMS, help='room recordings (repo bags/); "" = skip')
    ap.add_argument('--pose-offset', type=pose_offsets, default='0,-0.06', metavar='S[,S...]',
                    help='seconds to shift pose lookup (default: 0,-0.06; negative: earlier)')
    ap.add_argument('--jobs', type=int, default=min(8, os.cpu_count() or 1),
                    help='parallel replay workers; 1 runs serially')
    ap.add_argument('--csv', help='write one row per variant and pose offset')
    args = ap.parse_args(argv)
    if args.jobs < 1:
        ap.error('--jobs must be positive')
    paths = list(slice_paths(args.slices))
    if not paths:
        ap.error(f'no field recordings with /radar/live_points under {args.slices}')
    base = field_params()
    variants = audit_variants(base)
    print(f'Auditing {len(variants)} options on {len(paths)} field recordings at '
          f'{len(args.pose_offset)} pose offsets.', flush=True)
    fields, rooms = run_scores(paths, args.pose_offset, args.rooms, base, variants, args.jobs)
    print('Deltas = variant minus defaults; person flags: - lost, + gained with the variant.')
    print('Defaults: prioritize lost people and room regressions, then gains, fewer false '
          f'alerts,\nthen avoiding seen losses >= {SEEN_GUARD_PP:g} pp, then fewer extra IDs or '
          'alerts,\nthen higher seen or coverage (first difference wins).\n'
          'Opt-ins: try promoting only with a matched baseline person, no losses, 10/10 rooms,\n'
          'fewer alerts and no increase in extra IDs or false alerts.')
    out = []
    for i, offset in enumerate(args.pose_offset):
        rows = print_audit(offset, variants, fields[i * len(paths):(i + 1) * len(paths)], rooms)
        out.extend(rows)
    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(out[0]))
            writer.writeheader()
            writer.writerows(out)


if __name__ == '__main__':
    main()
