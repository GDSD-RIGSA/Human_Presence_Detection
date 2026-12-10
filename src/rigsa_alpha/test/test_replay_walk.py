"""tools/replay_walk.py on a small synthetic walking-B2 recording (rosbag2, no ROS graph)."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))

from rigsa_alpha.common import make_cloud, make_tf, yaw_quat  # noqa: E402
from replay_walk import Recording, field_params, render_svg, replay  # noqa: E402

MOUNT = np.array([0.34, 0.0, 0.30])
BASE_Z = 0.5
CHAIR = np.array([4.0, 1.2])
ROBOT_V = np.array([0.4, 0.0])


def write_walk_bag(path, seconds=6.0):
    """B2 walking +x at 0.4 m/s past a static chair while a person walks +y in front of it."""
    import rosbag2_py
    from builtin_interfaces.msg import Time
    from rclpy.serialization import serialize_message
    from tf2_msgs.msg import TFMessage
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(path), storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    for name, kind in (('/radar/live_points', 'sensor_msgs/msg/PointCloud2'),
                       ('/tf', 'tf2_msgs/msg/TFMessage'),
                       ('/tf_static', 'tf2_msgs/msg/TFMessage')):
        writer.create_topic(rosbag2_py.TopicMetadata(name=name, type=kind,
                                                     serialization_format='cdr'))
    rng = np.random.default_rng(3)
    t0 = 1_000 * 10**9

    def stamp(ns):
        return Time(sec=ns // 10**9, nanosec=ns % 10**9)

    writer.write('/tf_static', serialize_message(TFMessage(transforms=[
        make_tf(stamp(t0), 'base_link', 'radar_link', MOUNT)])), t0)
    for k in range(int(seconds * 20) + 1):          # pose at 20 Hz
        ns = t0 + k * 50_000_000
        x = ROBOT_V[0] * k * 0.05
        writer.write('/tf', serialize_message(TFMessage(transforms=[
            make_tf(stamp(ns), 'map', 'base_link', (x, 0.0, BASE_Z), yaw_quat(0.0))])), ns)
    for k in range(int(seconds * 10)):                # radar at 10 Hz
        ns = t0 + k * 100_000_000 + 25_000_000
        t = (ns - t0) * 1e-9
        radar = np.array([ROBOT_V[0] * t + MOUNT[0], 0.0])
        rows = []
        for center, vel, n in ((CHAIR, np.zeros(2), 6),
                               (np.array([5.0, -2.0 + 0.6 * t]), np.array([0.0, 0.6]), 8)):
            world = np.column_stack([rng.normal(center[0], 0.12, n),
                                     rng.normal(center[1], 0.12, n), rng.uniform(0.3, 1.5, n)])
            ray = world[:, :2] - radar
            doppler = ray @ (vel - ROBOT_V) / np.hypot(ray[:, 0], ray[:, 1])
            rows.append(np.column_stack([ray, world[:, 2] - BASE_Z - MOUNT[2],
                                         np.full(n, 25.0), doppler]))
        writer.write('/radar/live_points', serialize_message(make_cloud(np.vstack(rows),
                                                                        stamp(ns))), ns)
    del writer   # closes the bag


@pytest.fixture(scope='module')
def walk_bag(tmp_path_factory):
    pytest.importorskip('rosbag2_py')
    path = tmp_path_factory.mktemp('bags') / 'walk'
    write_walk_bag(path)
    return Recording(str(path))


def test_field_tuning_alerts_only_on_the_walker_of_a_walking_recording(walk_bag):
    # Act
    run = replay(walk_bag, field_params())
    # Assert: one alert, on the walker's line (x = 5), and no furniture-like track
    assert len(run['alerts']) == 1
    assert run['alerts'][0]['x'] == pytest.approx(5.0, abs=0.5)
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


def test_the_map_shows_the_robot_path_tracks_and_alerts(walk_bag):
    # Act
    svg = render_svg(walk_bag, replay(walk_bag, field_params()), 'walk')
    # Assert
    assert svg.startswith('<svg') and svg.count('<polyline') >= 2 and '#1 ' in svg
