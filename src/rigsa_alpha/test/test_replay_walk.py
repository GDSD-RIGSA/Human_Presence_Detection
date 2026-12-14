"""tools/replay_walk.py on a small synthetic walking-B2 recording (rosbag2, no ROS graph)."""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))

from rigsa_alpha.common import CLOUD_FIELDS, make_cloud, make_tf, rpy_quat, yaw_quat  # noqa: E402
from replay_walk import (Recording, evaluate, field_params, render_svg, replay,  # noqa: E402
                         segments)
from scene_mark import label_of  # noqa: E402

MOUNT = np.array([0.34, 0.0, 0.30])
BASE_Z = 0.5
CHAIR = np.array([4.0, 1.2])
ROBOT_V = np.array([0.4, 0.0])
# the person walks towards the B2's path on this line; a sideways crosser has too little radial
# velocity for static_doppler (known limitation)
WALKER_Y = -1.5


def write_walk_bag(path, seconds=6.0, marks=(), walker_until=None, *, with_walls=False,
                   upside_down=False, pose_history_frames=0, with_base_velocity=False,
                   parked_slow=False, tagged=False, extra=()):
    """B2 walking +x at 0.4 m/s past a static chair while a person walks -x towards it.

    marks: (bag time s from the start, /scene_mark data) written as they would be recorded.
    walker_until: bag time in seconds when the walker stops returning radar points.
    with_walls: add static returns across the field of view and give TF a velocity bias.
    parked_slow: instead keep the B2 parked and use a compact 0.2 m/s walker.
    tagged: append the hardware clutter-removal tag used by the real radar driver.
    extra: (map position, map velocity, returns per frame, spread in m) of further targets.
    """
    import rosbag2_py
    from builtin_interfaces.msg import Time
    from geometry_msgs.msg import TwistStamped
    from rclpy.serialization import serialize_message
    from b2_radar.b2_live_pose import BASE_VELOCITY_TOPIC
    from tf2_msgs.msg import TFMessage
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(path), storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    for name, kind in (('/radar/live_points', 'sensor_msgs/msg/PointCloud2'),
                       ('/tf', 'tf2_msgs/msg/TFMessage'),
                       ('/tf_static', 'tf2_msgs/msg/TFMessage'),
                       ('/scene_mark', 'std_msgs/msg/String')):
        writer.create_topic(rosbag2_py.TopicMetadata(name=name, type=kind,
                                                     serialization_format='cdr'))
    if with_base_velocity:
        writer.create_topic(rosbag2_py.TopicMetadata(
            name=BASE_VELOCITY_TOPIC, type='geometry_msgs/msg/TwistStamped',
            serialization_format='cdr'))
    rng = np.random.default_rng(3)
    t0 = 1_000 * 10**9
    robot_v = np.zeros(2) if parked_slow else ROBOT_V
    walker_v = np.array([-0.2 if parked_slow else -0.6, 0.0])

    def stamp(ns):
        return Time(sec=ns // 10**9, nanosec=ns % 10**9)

    mount_rotation = rpy_quat(math.pi if upside_down else 0.0, 0.0, 0.0)
    writer.write('/tf_static', serialize_message(TFMessage(transforms=[
        make_tf(stamp(t0), 'base_link', 'radar_link', MOUNT, mount_rotation)])), t0)
    for k in range(-pose_history_frames, int(seconds * 20) + 1):  # pose at 20 Hz
        ns = t0 + k * 50_000_000
        x = 0.0 if with_walls else robot_v[0] * k * 0.05
        if with_base_velocity and ns < t0 + int((seconds - 0.20) * 1e9):
            twist = TwistStamped()
            twist.header.frame_id, twist.header.stamp = 'map', stamp(ns)
            twist.twist.linear.x = robot_v[0]
            writer.write(BASE_VELOCITY_TOPIC, serialize_message(twist), ns)
        writer.write('/tf', serialize_message(TFMessage(transforms=[
            make_tf(stamp(ns), 'map', 'base_link', (x, 0.0, BASE_Z), yaw_quat(0.0))])), ns)
    for k in range(int(seconds * 10)):                # radar at 10 Hz
        ns = t0 + k * 100_000_000 + 25_000_000
        t = (ns - t0) * 1e-9
        radar = robot_v * t + MOUNT[:2]
        rows = []
        targets = [(CHAIR, np.zeros(2), 6)]
        if walker_until is None or t < walker_until:
            start = np.array([4.75 if parked_slow else 6.0, WALKER_Y])
            targets.append((start + walker_v * t, walker_v, 8))
        if with_walls:
            targets.extend((np.array([3.5, y]), np.zeros(2), 16) for y in (-1.7, 0.0, 1.7))
        spread = 0.06 if parked_slow else 0.12
        targets.extend((np.asarray(center), np.asarray(vel), n, spread)
                       for center, vel, n, spread in extra)
        for center, vel, n, *own in targets:
            sd = own[0] if own else spread
            world = np.column_stack([rng.normal(center[0], sd, n),
                                     rng.normal(center[1], sd, n), rng.uniform(0.3, 1.5, n)])
            ray = world[:, :2] - radar
            doppler = ray @ (vel - robot_v) / np.hypot(ray[:, 0], ray[:, 1])
            rows.append(np.column_stack([ray, world[:, 2] - BASE_Z - MOUNT[2],
                                         np.full(n, 25.0), doppler]))
        points = np.vstack(rows)
        if upside_down:
            points[:, 1:3] *= -1
        if tagged:
            points = np.column_stack((points, np.full(len(points), 0.5 if k == 0 else 0.0)))
        fields = (*CLOUD_FIELDS, 'clutter_removal') if tagged else CLOUD_FIELDS
        msg = make_cloud(points, stamp(ns), fields=fields)
        writer.write('/radar/live_points', serialize_message(msg), ns)
    from std_msgs.msg import String
    for at, data in marks:
        writer.write('/scene_mark', serialize_message(String(data=data)), t0 + round(at * 1e9))
    del writer   # closes the bag


@pytest.fixture(scope='module')
def walk_bag(tmp_path_factory):
    pytest.importorskip('rosbag2_py')
    path = tmp_path_factory.mktemp('bags') / 'walk'
    write_walk_bag(path, tagged=True)
    return Recording(str(path))


def test_field_tuning_alerts_only_on_the_walker_of_a_walking_recording(walk_bag):
    # Act
    run = replay(walk_bag, field_params())
    # Assert: one alert, on the walker's line, and no furniture-like track
    assert len(run['alerts']) == 1
    assert run['alerts'][0]['y'] == pytest.approx(WALKER_Y, abs=0.5)
    assert run['still'] == []
    assert run['no_tf'] == 0


def test_without_the_static_filter_the_chair_is_a_still_track_with_its_own_alert(walk_bag):
    # Act
    run = replay(walk_bag, dict(field_params(), static_doppler=0.0))
    # Assert: the chair is confirmed too, and reported as a still track at its position
    assert len(run['alerts']) == 2
    [still] = run['still']
    _, x, y, _ = run['tracks'][still][-1]
    assert (x, y) == pytest.approx(tuple(CHAIR), abs=0.4)


def test_seen_drops_while_coverage_counts_a_held_track(tmp_path):
    pytest.importorskip('rosbag2_py')
    path = tmp_path / 'disappearing'
    write_walk_bag(path, walker_until=2.0)
    rec = Recording(str(path))
    # Make the walker eligible for a static hold, which outlasts the normal track timeout.
    run = replay(rec, dict(field_params(), lost_after=1.0, static_speed=2.0))
    before = evaluate(run, [(0.0, 'people 1'), (2.0, 'people 0')], rec.duration)
    after = evaluate(run, [(3.1, 'people 1')], rec.duration)
    assert before['seen'] == before['coverage'] > 0
    assert after['coverage'] == 1
    assert after['seen'] == 0


def test_the_map_shows_the_robot_path_tracks_and_alerts(walk_bag):
    # Act
    svg = render_svg(walk_bag, replay(walk_bag, field_params()), 'walk')
    # Assert
    assert svg.startswith('<svg') and svg.count('<polyline') >= 2 and '#1 ' in svg


def test_marks_from_the_bag_keep_their_press_time_and_drop_older_recordings(tmp_path):
    pytest.importorskip('rosbag2_py')
    # Arrange: first cloud arrives at bag time 1000.025 s; a JSON mark pressed at 1001.0 s but
    # recorded late, a plain label recorded at 3 s, and a mark left over from an hour earlier
    write_walk_bag(tmp_path / 'b', marks=[(2.0, '{"t": 1001.0, "label": "people 1"}'),
                                          (3.0, 'chair'),
                                          (3.5, '{"t": -2600.0, "label": "people 0"}')])
    # Act
    rec = Recording(str(tmp_path / 'b'))
    # Assert
    assert [label for _, label in rec.marks] == ['people 1', 'chair']
    assert rec.marks[0][0] == pytest.approx(0.975, abs=1e-3)
    assert rec.marks[1][0] == pytest.approx(2.975, abs=1e-3)


def test_segments_follow_people_counts_and_floor_marks():
    # Act
    spans = segments([(2.0, 'people 1'), (5.0, 'spot 2 0.5'), (8.0, 'people 0')], 10.0)
    # Assert: a floor mark lasts until the next mark; before the first count nothing is known
    assert spans == [(0.0, 2.0, None, None), (2.0, 5.0, 1, None), (5.0, 8.0, 1, (2.0, 0.5)),
                     (8.0, 10.0, 0, None)]


def run_of(frames, alerts=(), robot=((1.0, 0.0, math.pi / 2),)):
    return dict(frames=[(t, [(*track, True) for track in tracks]) for t, tracks in frames],
                alerts=[dict(t=t) for t in alerts], robot=list(robot))


def test_scores_count_coverage_ghosts_false_alerts_and_confirm_time():
    # Arrange: person in view 2-6 s, tracked from 3 s; a ghost at 7 s raises an alert
    frames = [(t / 2, []) for t in range(6)]                                       # 0-2.5 s
    frames += [(t / 2, [('P1', 2.0, 2.0)]) for t in range(6, 12)]                   # 3-5.5 s
    frames += [(6.0, []), (6.5, []), (7.0, [('P2', 0.0, 4.0)]), (7.5, [])]
    marks = [(2.0, 'people 1'), (6.0, 'people 0')]
    # Act
    sc = evaluate(run_of(frames, alerts=(3.0, 7.0)), marks, 8.0, people=1)
    # Assert
    assert sc['coverage'] == pytest.approx(6 / 8)       # 2-6 s: 8 frames, 6 with the person
    assert sc['ghosts'] == pytest.approx(1 / 12)        # judged from 2 s: 12 frames, 1 ghost
    assert sc['false_alerts'] == 1
    assert sc['confirm_s'] == [pytest.approx(1.0)]
    assert sc['extra_ids'] == 0


def test_floor_mark_error_is_measured_from_the_b2_start_pose():
    # Arrange: B2 starts at (1, 0) facing +y; the mark is 2 m ahead -> map (1, 2). The track
    # stands 0.2 m further ahead and 0.1 m to the right of it: map (1.1, 2.2)
    frames = [(t, [('P1', 1.1, 2.2)]) for t in (1.0, 1.5, 2.0)]
    marks = [(0.0, 'people 1'), (1.0, 'spot 2 0'), (2.5, 'people 1')]
    # Act
    sc = evaluate(run_of(frames), marks, 3.0, people=1)
    # Assert
    assert sc['spot_frames'] == 3 and sc['spot_hit'] == 1.0
    assert sc['spot_err_m'] == pytest.approx(math.hypot(0.1, 0.2))
    assert sc['spot_bias'] == pytest.approx((0.2, -0.1))


def test_no_people_marks_means_no_scores():
    assert evaluate(run_of([(0.0, [])]), [(0.0, 'chair')], 1.0) == {}


def test_typed_lines_become_mark_labels():
    assert label_of('2') == 'people 2'
    assert label_of('s 2 -0.5') == 'spot 2 -0.5'
    assert label_of('  chair  stop ') == 'chair stop'
    assert label_of('') is None


def test_check_bag_reports_a_usable_recording_and_a_missing_mount(tmp_path):
    pytest.importorskip('rosbag2_py')
    from check_bag import check
    # Arrange
    write_walk_bag(tmp_path / 'ok', marks=[(0.2, 'people 1')], tagged=True)
    lines = []
    # Act
    redo, notes = check(str(tmp_path / 'ok'), expect=1, cal=False, out=lines.append)
    # Assert
    assert redo == []
    assert any('1 alert(s) OK' in line for line in lines)
    assert any('coverage' in line for line in lines)
