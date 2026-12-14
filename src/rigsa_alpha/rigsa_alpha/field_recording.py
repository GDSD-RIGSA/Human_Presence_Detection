"""Shared configuration and on-disk format for operator-side field recordings."""

import argparse
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

RADAR_TOPIC = '/radar/live_points'
VELOCITY_TOPIC = '/b2/base_velocity'
MARK_TOPIC = '/scene_mark'
STATE_TOPIC = '/sportmodestate'
REC_TOPICS = (RADAR_TOPIC, '/tf', '/tf_static', '/alerts', MARK_TOPIC, VELOCITY_TOPIC,
              STATE_TOPIC)


@dataclass(frozen=True)
class Preset:
    scene: str
    title: str
    people: int
    instructions: str
    tuning: str


PRESETS = (
    Preset('cross_behind', 'Cross behind', 2,
           '45 s: B2 walking; one teammate approaches and a second crosses behind. '
           'Mark both paths and the crossing.',
           'kf_tentative_jump_m, kf_max_jump_m'),
    Preset('far_reflector', 'Far reflector', 1,
           '45 s: Walk the B2 past hard clutter 5–9 m out, first alone and then with a slow '
           'walker beside it. Mark the reflector and the walker.',
           'clutter_map_hits, clutter_confirm_m, far point minimums, doppler_check_m'),
    Preset('return_along_bearing', 'Return along bearing', 1,
           '45 s: B2 parked or creeping; one walker recedes and returns along the same '
           'bearing after a 4–8 s gap. Mark the return and both passes.',
           'radial_reacquire, lost_after, reacquire_m'),
    Preset('abreast', 'Abreast', 2,
           '30 s: Two people walk abreast at the same speed, then split up. '
           'Mark both at simultaneous waypoints.',
           'ghost_filter, ghost_ratio, id_merge_m, angle merge'),
    Preset('follower', 'Follower', 2,
           '30 s: One person follows 1–3 m directly behind another, then steps aside. '
           'Mark both while in line.',
           'ghost_behind_doppler, ID merge'),
    Preset('parked_echoes', 'Parked echoes', 1,
           '25 s each: In a reflective space record a brief walk-in beyond 5 m, then a '
           'separate sustained walk-in. Mark the person’s path.',
           'parked_echo_filter'),
    Preset('standing_then_gesturing', 'Standing, then gesturing', 1,
           '25 s: Start with a person standing still, then gesture, walk normally and '
           'slow to about 0.25 m/s of radial motion. Mark gesture and slow.',
           'static_doppler, track_refresh_doppler, fresh_confirm'),
    Preset('sitting', 'Sitting', 1,
           '35 s: Walk in, sit for 10 s, then stand and walk out. Mark sit and stand, '
           'and the seat with s X Y.',
           'static hold, ID continuity'),
    Preset('fan_or_door', 'Fan or door', 1,
           '30 s: B2 walks past an operating fan or swinging door with nobody in view, '
           'then repeats with a person nearby. Mark the nuisance and the person.',
           'fresh_confirm, clutter checks'),
    Preset('empty_turns', 'Empty turns', 0,
           '45 s: With nobody in view, walk, accelerate, brake and turn at least 45° '
           'near walls. Mark the turns.',
           'mount/timing calibration, ego_doppler_fit, static filter'),
    Preset('walker_on_a_slope', 'Walker on a slope', 1,
           '30 s: Traverse a gentle slope with a walker approaching, receding and crossing '
           'measured waypoints. Mark the slope and each pass.',
           'height_band, kf_doppler_update, report_doppler_sigma'),
    Preset('radial_jogger', 'Radial jogger', 1,
           '25 s: Jog toward and away from the radar, safely separated from the B2, above '
           '2 m/s relative radial speed. Mark both passes.',
           'doppler_period, doppler_check_m'),
)


def bag_root():
    return Path(os.environ.get('BAG_DIR') or '~/rigsa_bags').expanduser().absolute()


def bag_path(root, scene, now=None):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', scene):
        raise ValueError('Enter a scene name using letters, digits, _ and -.')
    now = datetime.now() if now is None else now
    return root / f'{now:%Y%m%d_%H%M%S}_{scene}'


def raw_path(bag):
    return bag.parent / 'raw' / f'{bag.name}_raw'


def record_args(bag, topics=REC_TOPICS):
    return ('bag', 'record', '-o', str(bag), *topics)


def mark_label(line):
    words = line.split()
    if not words:
        return None
    if len(words) == 1 and words[0].isdecimal():
        return f'people {int(words[0])}'
    if words[0] in ('s', 'spot') and len(words) == 3:
        try:
            return 'spot %g %g' % (float(words[1]), float(words[2]))
        except ValueError:
            pass
    return ' '.join(words)


def mark_data(label, unix_s):
    return json.dumps({'t': round(unix_s, 3), 'label': label})


def people_count(label):
    words = label.split()
    if len(words) == 2 and words[0] == 'people':
        try:
            n = int(words[1])
            if n >= 0:
                return n
        except ValueError:
            pass
    return None


def _mapping(path):
    import yaml
    with path.open(encoding='utf-8') as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f'{path.name} is not a YAML mapping')
    return value


def _bag_info(bag):
    return _mapping(bag / 'metadata.yaml')['rosbag2_bagfile_information']


def _first_radar_ns(bag, metadata):
    # Use bag receive time, like replay_walk.parse_mark, not the cloud header stamp. The
    # panel may join the topic before the recorder, or have a different callback delay.
    if not any(t['topic_metadata']['name'] == RADAR_TOPIC and t['message_count'] > 0
               for t in metadata['topics_with_message_count']):
        return None
    import rosbag2_py
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=metadata['storage_identifier']),
                rosbag2_py.ConverterOptions('', ''))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[RADAR_TOPIC]))
    return reader.read_next()[2] if reader.has_next() else None


def write_truth(bag, marks, suggested_people, fallback_ns):
    import yaml
    metadata = _bag_info(bag)
    first_ns = _first_radar_ns(bag, metadata)
    # The marks are still useful as a record of what happened if there was no radar;
    # no replay is possible for that bag and the UI explicitly reports that fact.
    origin_ns = first_ns if first_ns is not None else fallback_ns
    counts = [n for _, label in marks if (n := people_count(label)) is not None]
    truth = {'people': max(counts, default=suggested_people), 'bag_marks': False,
             'marks': [{'t': round((at - origin_ns) / 1e9, 3), 'label': label}
                       for at, label in marks]}
    tmp = bag / 'truth.yaml.tmp'
    with tmp.open('w', encoding='utf-8') as stream:
        yaml.safe_dump(truth, stream, sort_keys=False, allow_unicode=True)
    tmp.replace(bag / 'truth.yaml')
    return first_ns is not None


def folder_bytes(path):
    try:
        with os.scandir(path) as entries:
            return sum(entry.stat().st_size for entry in entries if entry.is_file())
    except FileNotFoundError:
        return 0


@dataclass(frozen=True)
class SavedRecording:
    path: Path
    started_ns: int
    duration_s: float
    size: int
    people: object


def scan_recordings(root):
    import yaml
    rows = []
    for metadata in root.glob('*/metadata.yaml'):
        bag = metadata.parent
        try:
            info = _bag_info(bag)
            start = int(info['starting_time']['nanoseconds_since_epoch'])
            duration = int(info['duration']['nanoseconds']) / 1e9
            size = folder_bytes(bag)
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
            continue                    # not a finalized rosbag2 recording
        try:
            people = _mapping(bag / 'truth.yaml').get('people')
        except (OSError, ValueError, yaml.YAMLError):
            people = None               # CLI bags may not have labels
        rows.append(SavedRecording(bag, start, duration, size, people))
    return sorted(rows, key=lambda row: (row.started_ns, row.path.name), reverse=True)


def _exec_recorder(parent, args):
    # QProcess on Qt 5 has no pre-exec hook. Keep the PID when exec'ing ros2, but
    # isolate terminal/launch group signals and request a flush even if the panel dies.
    import ctypes
    import signal
    import sys
    if sys.platform == 'linux':
        os.setsid()
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGINT, 0, 0, 0) != 0:  # Linux PR_SET_PDEATHSIG
            raise OSError(ctypes.get_errno(), 'cannot set recorder parent-death signal')
        if os.getppid() != parent:
            return
    os.execvp('ros2', ['ros2', *args])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    plan = commands.add_parser('plan')
    plan.add_argument('scene')
    commands.add_parser('presets')
    execute = commands.add_parser('exec-recorder')
    execute.add_argument('parent', type=int)
    execute.add_argument('ros_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == 'exec-recorder':
        _exec_recorder(args.parent, args.ros_args)
    elif args.command == 'presets':
        for p in PRESETS:
            print(f'{p.scene} ({p.people} people) — {p.title}: {p.instructions} ({p.tuning})')
    else:
        try:
            bag = bag_path(bag_root(), args.scene)
        except ValueError as exc:
            parser.error(str(exc))
        print(bag, raw_path(bag), STATE_TOPIC, *REC_TOPICS, sep='\n')


if __name__ == '__main__':
    main()
