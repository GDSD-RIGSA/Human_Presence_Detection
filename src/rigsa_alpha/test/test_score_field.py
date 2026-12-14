"""Field scoring and option audits: room guards, labels, and scoring decisions."""
import csv
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))

from audit_options import (arrival_candidates, audit_variants, audit_verdict,  # noqa: E402
                           main as audit_main, match_people, named_candidates, named_checks)
from replay_walk import field_params, replay, replay_many  # noqa: E402
from score_field import (ROOM_PEOPLE, ROOMS, load_slices, print_table, read_baseline,  # noqa: E402
                         score_rooms, score_slice)
from test_replay_walk import WALKER_Y, write_walk_bag  # noqa: E402


@pytest.mark.skipif(not os.path.isdir(ROOMS), reason='repo bags/ not available')
def test_field_tuning_raises_one_alert_per_person_in_the_room_recordings():
    pytest.importorskip('rosbag2_py')
    # Act
    alerts = {r['name']: r['alerts'] for r in score_rooms(ROOMS, field_params())}
    # Assert: no duplicate or missed alerts in any room, including the four-person scene.
    assert alerts == ROOM_PEOPLE


def test_a_truth_mount_replaces_the_recorded_one_and_raw_recordings_are_skipped(tmp_path):
    pytest.importorskip('rosbag2_py')
    import rosbag2_py
    # Arrange: a walk recorded with the mount upside down (truth.yaml corrects it), and a
    # recording without radar clouds
    write_walk_bag(tmp_path / 'flipped')
    (tmp_path / 'flipped' / 'truth.yaml').write_text(
        'people: 1\nmount: "0.34 0 0.30 0 0 3.14159"\n')
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(tmp_path / 'raw'), storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    writer.create_topic(rosbag2_py.TopicMetadata(name='/tf', type='tf2_msgs/msg/TFMessage',
                                                 serialization_format='cdr'))
    del writer
    # Act
    [(rec, _, people)] = load_slices(str(tmp_path), quiet=True)
    run = replay(rec, field_params())
    # Assert: the radar is read upside down, so the walker shows up mirrored
    assert people == 1
    assert run['alerts'][0]['y'] == pytest.approx(-WALKER_Y, abs=0.5)


def test_a_recording_without_people_counts_every_alert_as_false(tmp_path):
    pytest.importorskip('rosbag2_py')
    # Arrange: truth says nobody was there, and there are no marks
    write_walk_bag(tmp_path / 'empty', tagged=True)
    (tmp_path / 'empty' / 'truth.yaml').write_text('people: 0\n')
    [(rec, marks, people)] = load_slices(str(tmp_path), quiet=True)
    # Act
    row = score_slice(rec, marks, people, field_params(), 0.0)
    # Assert: the walker's alert is a false alert; no extra IDs without people in view
    assert row['alerts'] == 1 and row['false'] == 1
    assert row['extra'] is None
    assert row['seen'] is None


def test_baseline_without_seen_shows_missing_value(tmp_path, capsys):
    baseline = tmp_path / 'old.csv'
    baseline.write_text('name,people,alerts,false,extra,coverage,ghosts,still\n'
                        'walk,1,1,0,0,1.0,0.0,0\n')
    row = dict(name='walk', kind='field', people=1, alerts=1, false=0, extra=0,
               coverage=1.0, seen=0.625, ghosts=0.0, still=0, teleports=0, jumps=0, inherited=0)
    print_table([row], read_baseline(baseline))
    assert '62 % (-)' in capsys.readouterr().out


def test_audit_reverts_field_settings_to_detector_values_and_includes_opt_ins():
    variants = audit_variants(field_params())
    defaults = [over for kind, over in variants if kind == 'default']
    assert all(len(over) == 1 for over in defaults)
    reverted = {key: value for over in defaults for key, value in over.items()}
    assert reverted['height_band'] is True
    assert reverted['min_points_r0'] == 2.0
    assert reverted['kf_tentative_jump_m'] == 0.0
    assert reverted['radial_reacquire'] is False
    assert reverted['parked_slow_mover'] is False
    assert 'id_merge_hits' not in reverted
    experiments = [over for kind, over in variants if kind == 'opt-in']
    assert experiments == [
        {'kf_max_jump_m': 2.5},
        {'parked_echo_filter': True},
        {'kf_doppler_update': 0.3},
        {'report_doppler_sigma': 0.5},
        {'ego_doppler_fit': True},
        {'id_merge_angle_doppler': 0.25, 'id_merge_strength': 1.4},
        {'ghost_behind_doppler': 0.45},
        {'fresh_confirm': True},
    ]


@pytest.mark.parametrize('kind,changes,lost,gained,rooms,checked,expected', [
    ('default', {'alerts': -2}, ['Alice'], [], (10, 10), True, 'default helps'),
    ('default', {'alerts': -2}, [], [], (9, 10), True, 'default helps'),
    ('default', {'alerts': 1}, [], ['Alice'], (10, 10), True, 'default hurts'),
    ('default', {'false': 1, 'alerts': -2}, [], [], (10, 10), True, 'default helps'),
    ('default', {'seen': -10.0, 'alerts': -2}, [], [], (10, 10), True, 'default helps'),
    ('default', {'seen': 10.0, 'extra': 1}, [], [], (10, 10), True, 'default helps'),
    ('default', {'seen': -2.0}, [], [], (10, 10), True, 'default helps'),
    ('default', {}, [], [], (10, 10), True, 'no effect'),
    ('opt-in', {'alerts': -2}, ['Alice'], [], (10, 10), True, 'keep off'),
    ('opt-in', {'alerts': -2}, [], [], (9, 9), True, 'keep off'),
    ('opt-in', {'alerts': -2}, [], [], (10, 10), False, 'keep off'),
    ('opt-in', {'alerts': -2, 'extra': 1}, [], [], (10, 10), True, 'keep off'),
    ('opt-in', {'alerts': -2, 'false': 1}, [], [], (10, 10), True, 'keep off'),
    ('opt-in', {}, [], [], (10, 10), True, 'keep off'),
    ('opt-in', {'alerts': -2, 'extra': -1}, [], [], (10, 10), True, 'try promoting'),
])
def test_audit_verdict(kind, changes, lost, gained, rooms, checked, expected):
    delta = dict(alerts=0, extra=0, false=0, coverage=None, seen=None)
    delta.update(changes)
    assert audit_verdict(kind, delta, lost, gained, rooms, 10, checked) == expected


def test_person_marks_distinguish_which_of_two_nearby_people_alerts():
    # The B2 starts facing +y; "abreast" is separated only by 1 m.
    checks = named_checks([(4.0, 'person Alice 5 0'), (4.0, 'person Bob 5 1')])
    run = dict(robot=[(2.0, 3.0, 1.57079632679)])
    base = dict(run, alerts=[dict(t=4.0, track='P1', x=2.0, y=8.0)])
    trial = dict(run, alerts=[dict(t=4.0, track='P1', x=1.0, y=8.0)])
    assert match_people(named_candidates(base, checks)) == {'Alice'}
    assert match_people(named_candidates(trial, checks)) == {'Bob'}


def test_legacy_people_marks_do_not_credit_late_or_repeat_alerts():
    marks = [(0.0, 'people 0'), (1.0, 'people 1'), (15.0, 'people 2'),
             (32.0, 'people 0'), (35.0, 'people 1')]
    run = dict(alerts=[dict(t=2.0, track='P1'), dict(t=26.0, track='P2'),
                       dict(t=36.0, track='P3')])
    assert match_people(arrival_candidates(run, marks)) == {'arrival 1 at 1.0s'}
    # Without the initial zero, the walker may already have alerted before the first mark.
    assert not match_people(arrival_candidates(run, marks[1:]))


def test_shared_replay_preserves_tf_velocity_when_the_first_detector_does_not_need_it(tmp_path):
    pytest.importorskip('rosbag2_py')
    write_walk_bag(tmp_path / 'walk')
    [(rec, _, _)] = load_slices(str(tmp_path), quiet=True)
    field = field_params()
    _, shared = replay_many(rec, ({}, field), -0.06)
    assert shared == replay(rec, field, -0.06)


def test_audit_field_bag_reports_the_extra_chair_alert(tmp_path, capsys):
    pytest.importorskip('rosbag2_py')
    write_walk_bag(tmp_path / 'walk')
    (tmp_path / 'walk' / 'truth.yaml').write_text(
        'people: 1\nmarks:\n'
        '  - {t: 0.0, label: people 1}\n'
        '  - {t: 1.25, label: person walker 5.25 -1.5}\n')
    output = tmp_path / 'audit.csv'
    audit_main(['--slices', str(tmp_path), '--rooms', '', '--jobs', '1',
                '--pose-offset', '0', '--csv', str(output)])
    assert 'Baseline matches 1/1 person checks' in capsys.readouterr().out
    with output.open(newline='') as f:
        by_variant = {row['variant']: row for row in csv.DictReader(f)}
    without_filter = by_variant['static_doppler=0.0']
    assert without_filter['delta_alerts'] == without_filter['delta_extra_ids'] == '1'
    assert without_filter['lost_people'] == ''
    assert without_filter['verdict'] == 'default helps'
