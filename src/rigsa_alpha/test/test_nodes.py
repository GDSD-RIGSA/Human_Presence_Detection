"""Logic inside the ROS nodes (alert geometry, message handling, scoring) without a ROS graph.

Each node method is borrowed onto a small fake, as in test_radar_driver.py, so no rclpy.init(),
topics or timers are needed.
"""
import json
import math
from types import SimpleNamespace

import pytest

pytest.importorskip('rclpy')
pytest.importorskip('tf2_ros')
from builtin_interfaces.msg import Time  # noqa: E402
from rigsa_alpha.detector_node import DetectorNode  # noqa: E402
from rigsa_alpha.evaluator_node import FALSE_M, Evaluator  # noqa: E402
from rigsa_alpha.event_logger_node import EventLogger  # noqa: E402
from rigsa_alpha.track_paths import PathRecorder  # noqa: E402


class FakeLogger:
    """Records (level, text); accepts the throttle_duration_sec keyword like rclpy."""

    def __init__(self):
        self.lines = []

    def _add(self, level):
        return lambda text, **kw: self.lines.append((level, text))

    def __getattr__(self, level):
        return self._add(level)


def msg(payload):
    return SimpleNamespace(data=payload if isinstance(payload, str) else json.dumps(payload))


# ---------------------------------------------------------------- detector_node

class FakeDetectorNode:
    relative = DetectorNode.relative
    raise_alert = DetectorNode.raise_alert
    on_ack = DetectorNode.on_ack

    def __init__(self, detector='present'):
        self.sent = []
        self.states = []
        self.alert_pub = SimpleNamespace(publish=self.sent.append)
        self.log = FakeLogger()
        self.detector = (SimpleNamespace(set_state=lambda e, s: self.states.append((e, s)))
                         if detector else None)

    def get_logger(self):
        return self.log


def track(x, y, event=1, tid=3, n_points=12):
    return SimpleNamespace(pos=(x, y), event=event, id=tid, n_points=n_points,
                           trail=[(x - 0.5, y), (x, y)], first=98.0, last=100.5)


def test_relative_person_straight_ahead():
    # Arrange
    node = FakeDetectorNode()
    robot = (0.0, 0.0, 0.0)
    # Act
    dist, bearing = node.relative(track(3.0, 0.0), robot)
    # Assert
    assert dist == pytest.approx(3.0)
    assert bearing == pytest.approx(0.0)


def test_relative_bearing_follows_the_robot_heading():
    # Arrange: robot faces +y, person is 2 m along +y
    node = FakeDetectorNode()
    robot = (0.0, 0.0, math.pi / 2)
    # Act
    dist, bearing = node.relative(track(0.0, 2.0), robot)
    # Assert
    assert dist == pytest.approx(2.0)
    assert bearing == pytest.approx(0.0)


def test_relative_bearing_directly_behind_wraps_to_minus_180():
    # Arrange: boundary of the wrap, atan2 gives +180 and the range is [-180, 180)
    node = FakeDetectorNode()
    # Act
    _, bearing = node.relative(track(-2.0, 0.0), (0.0, 0.0, 0.0))
    # Assert
    assert bearing == pytest.approx(-180.0)


def test_relative_bearing_wraps_across_the_180_line():
    # Arrange: robot yaw 170 deg, person at absolute -170 deg, i.e. 20 deg to the robot's left
    node = FakeDetectorNode()
    ang = math.radians(-170)
    # Act
    _, bearing = node.relative(track(2 * math.cos(ang), 2 * math.sin(ang)),
                               (0.0, 0.0, math.radians(170)))
    # Assert
    assert bearing == pytest.approx(20.0)


def test_relative_person_on_the_robot_has_zero_distance():
    # Arrange / Act
    dist, bearing = FakeDetectorNode().relative(track(1.0, 1.0), (1.0, 1.0, 0.0))
    # Assert: no division by zero, atan2(0, 0) is 0
    assert dist == 0.0
    assert bearing == 0.0


def test_raise_alert_publishes_one_json_alert_with_geometry():
    # Arrange
    node = FakeDetectorNode()
    robot = (1.0, 1.0, 0.0)
    # Act
    node.raise_alert(track(1.0, 3.0, event=7, tid=4, n_points=15), robot, Time(sec=100))
    # Assert
    assert len(node.sent) == 1
    a = json.loads(node.sent[0].data)
    assert (a['event'], a['track'], a['n_points'], a['source']) == (7, 4, 15, 'radar')
    assert a['distance'] == 2.0
    assert a['bearing_deg'] == 90.0
    assert a['direction'] == '90° left'
    assert (a['x'], a['y'], a['robot_x'], a['robot_y']) == (1.0, 3.0, 1.0, 1.0)
    assert (a['trail'], a['age_s']) == ([[0.5, 3.0], [1.0, 3.0]], 2.5)
    assert node.log.lines[0][0] == 'info'


@pytest.mark.parametrize('y, direction', [(0.0, '0° left'), (-2.0, '90° right')])
def test_raise_alert_side_boundary(y, direction):
    # Arrange: bearing exactly 0 counts as left, any negative bearing is right
    node = FakeDetectorNode()
    # Act
    node.raise_alert(track(2.0 if y == 0.0 else 0.0, y), (0.0, 0.0, 0.0), Time(sec=1))
    # Assert
    assert json.loads(node.sent[0].data)['direction'] == direction


@pytest.mark.parametrize('action', ['ack', 'false_alarm'])
def test_on_ack_sets_track_state(action):
    # Arrange
    node = FakeDetectorNode()
    # Act
    node.on_ack(msg(dict(event=5, action=action)))
    # Assert
    assert node.states == [(5, action)]


@pytest.mark.parametrize('payload', ['not json', json.dumps(dict(event=5, action='delete')),
                                     json.dumps(dict(event=5))])
def test_on_ack_ignores_bad_or_unknown_actions(payload):
    # Arrange
    node = FakeDetectorNode()
    # Act
    node.on_ack(msg(payload))
    # Assert
    assert node.states == []


def test_on_ack_before_the_map_arrives_is_ignored():
    # Arrange: detector is created when /map arrives, so it is None until then
    node = FakeDetectorNode(detector=None)
    # Act
    node.on_ack(msg(dict(event=5, action='ack')))
    # Assert
    assert node.states == []


def test_radar_velocity_comes_from_the_radar_pose_change_and_is_none_without_history():
    # Arrange: radar_link moved 0.1 m along +x and 0.04 m along +y in the last 0.2 s
    from rclpy.time import Time as RosTime
    from rigsa_alpha.common import make_tf
    from rigsa_alpha.detector_node import radar_velocity
    from tf2_ros import Buffer
    buffer = Buffer()
    for sec, x, y in ((10.0, 1.0, 2.0), (10.2, 1.1, 2.04)):
        buffer.set_transform(
            make_tf(RosTime(seconds=sec).to_msg(), 'map', 'radar_link', (x, y, 0.8)), 'test')
    # Act
    v = radar_velocity(buffer, 'radar_link', RosTime(seconds=10.2))
    early = radar_velocity(buffer, 'radar_link', RosTime(seconds=10.1))
    # Assert: none before 0.2 s of history; then the pose change over 0.2 s
    assert early is None
    assert v == pytest.approx([0.5, 0.2])


@pytest.mark.parametrize('sec', [0.0, 0.059, 0.06])
def test_cloud_whose_shifted_stamp_is_at_or_before_ros_clock_zero_has_no_stamped_pose(sec):
    from rclpy.time import Time as RosTime
    from rigsa_alpha.detector_node import cloud_pose_time
    assert cloud_pose_time(RosTime(seconds=sec).to_msg(), -60_000_000) is None


@pytest.mark.parametrize('sec', [0.05, 0.2])
def test_tf_velocity_waits_until_two_explicit_times_are_available_near_clock_zero(sec):
    from rclpy.time import Time as RosTime
    from rigsa_alpha.common import make_tf
    from rigsa_alpha.detector_node import radar_velocity
    from tf2_ros import Buffer

    buffer = Buffer()
    for t, x in ((0.0, 0.0), (0.05, 0.05), (0.2, 0.2), (0.3, 0.3)):
        buffer.set_transform(
            make_tf(RosTime(seconds=t).to_msg(), 'map', 'radar_link', (x, 0.0, 0.0)), 'test')
    assert radar_velocity(buffer, 'radar_link', RosTime(seconds=sec)) is None


def test_b2_velocity_adds_turning_lever_arm_and_rejects_stale_or_future_samples():
    from geometry_msgs.msg import Point
    from rclpy.time import Time as RosTime
    from rigsa_alpha.common import make_cloud, make_tf
    from rigsa_alpha.detector_node import cloud_radar_velocities
    from tf2_ros import Buffer
    buffer = Buffer()
    scene_times = (10.0, 10.1, 10.2, 10.3, 10.4)
    for sec in scene_times:
        buffer.set_transform(
            make_tf(RosTime(seconds=sec).to_msg(), 'map', 'radar_link', (2., 1.34, 0.8)), 'test')
    msg = make_cloud([[3.0, 0.0, 0.0, 24.0, -1.0]], Time(sec=10), frame='radar_link')
    # The base heading is +y: yaw rotates the 34 cm offset to the left (towards -x).
    samples = [(10_150_000_000, 0.1, 0.2, 1.25), (10_450_000_000, 5.0, 0.0, 0.0)]
    coords = dict(samples=samples, sensor_xy=(2.0, 1.34), robot=Point(x=2.0, y=1.0))
    _, before_tf_warmup = cloud_radar_velocities(buffer, msg, RosTime(seconds=10.16), **coords)
    _, stale = cloud_radar_velocities(buffer, msg, RosTime(seconds=10.4), **coords)
    assert before_tf_warmup == pytest.approx((-0.325, 0.2))
    assert stale == pytest.approx((0.0, 0.0))


# ----------------------------------------------------------- event_logger_node

class FakeWriter:
    def __init__(self, reply=()):
        self.reply = list(reply)
        self.alerts = []
        self.actions = []
        self.new_runs = []
        self.next_run = None
        self.paths = {}

    def submit_alert(self, a):
        self.alerts.append(a)
        return self.reply

    def submit_action(self, d):
        self.actions.append(d)
        return self.reply

    def new_run(self, source):
        self.new_runs.append(source)
        return self.reply, self.next_run

    def submit_paths(self, paths):
        self.paths.update(paths)
        return []


class FakeLoggerNode:
    log = EventLogger.log
    on_alert = EventLogger.on_alert
    on_ack = EventLogger.on_ack
    begin_path = EventLogger.begin_path
    on_tracks = EventLogger.on_tracks
    on_new_run = EventLogger.on_new_run

    def __init__(self, reply=()):
        self.writer = FakeWriter(reply)
        self.logger = FakeLogger()
        self.recorder = PathRecorder()
        self.source = 'real_b2'
        self.run_error = None
        self.statuses = []

    def get_logger(self):
        return self.logger

    def publish_status(self):    # the real one also queries the store
        self.statuses.append(self.run_error)


def test_logger_forwards_a_valid_alert_to_the_writer():
    # Arrange
    node = FakeLoggerNode()
    alert = dict(event=1, x=1.0, y=2.0)
    # Act
    node.on_alert(msg(alert))
    # Assert
    assert node.writer.alerts == [alert]
    assert node.logger.lines == []


def test_logger_rejects_an_alert_that_is_not_json():
    # Arrange
    node = FakeLoggerNode()
    # Act
    node.on_alert(msg('{broken'))
    # Assert
    assert node.writer.alerts == []
    assert node.logger.lines[0][0] == 'error'
    assert 'not JSON' in node.logger.lines[0][1]


def test_logger_forwards_an_operator_action_and_rejects_bad_json():
    # Arrange
    node = FakeLoggerNode()
    # Act
    node.on_ack(msg(dict(event=2, action='ack')))
    node.on_ack(msg(''))
    # Assert
    assert node.writer.actions == [dict(event=2, action='ack')]
    assert [level for level, _ in node.logger.lines] == ['error']


def test_logger_follows_an_alerted_person_through_the_tracks_messages():
    # Arrange: an alert at t=100 s, then /tracks reports the person walking and a stranger
    node = FakeLoggerNode()
    stamp = '1970-01-01T00:01:40+00:00'
    node.on_alert(msg(dict(event=3, x=1.0, y=2.0, stamp=stamp, trail=[[0.4, 2.0]], age_s=1.0)))
    # Act
    node.on_tracks(msg(dict(stamp=101.0, tracks=[
        dict(track='P1', event=3, x=1.5, y=2.0), dict(track='P9', event=8, x=7.0, y=7.0)])))
    node.on_tracks(msg('not a tracks message'))
    # Assert: the path starts where the track was before the alert; the stranger has none
    paths = node.recorder.take_dirty()
    assert list(paths) == [3]
    assert [tuple(p) for p in paths[3]] == [(0.4, 2.0, 99.0), (1.0, 2.0, 100.0),
                                            (1.5, 2.0, 101.0)]


def test_logger_starts_a_new_run_for_the_operator_and_clears_the_paths():
    # Arrange
    node = FakeLoggerNode()
    node.on_alert(msg(dict(event=3, x=1.0, y=2.0, stamp='1970-01-01T00:01:40+00:00')))
    node.writer.next_run = 5
    # Act
    node.on_new_run(msg(dict(operator='alice')))
    # Assert: the writer opened the run for the same source; the old path is not followed
    assert node.writer.new_runs == ['real_b2']
    assert node.recorder.take_dirty() == {}
    assert node.statuses == [None] and node.run_error is None


def test_logger_reports_a_refused_new_run_once():
    # Arrange: the writer refuses (database down)
    node = FakeLoggerNode(reply=[('error', 'New patrol run refused: unreachable')])
    # Act
    node.on_new_run(msg('{}'))
    # Assert
    assert node.statuses == ['New patrol run refused: unreachable']
    assert node.run_error is None
    assert node.logger.lines == [('error', 'New patrol run refused: unreachable')]


def test_logger_logs_the_writers_messages_at_their_level():
    # Arrange
    node = FakeLoggerNode(reply=[('warn', 'a'), ('info', 'b')])
    # Act
    node.on_alert(msg(dict(event=1)))
    # Assert
    assert node.logger.lines == [('warn', 'a'), ('info', 'b')]


# --------------------------------------------------------------- evaluator_node

class FakeEvaluator:
    on_truth = Evaluator.on_truth
    on_alert = Evaluator.on_alert
    report = Evaluator.report

    def __init__(self):
        self.truth = []
        self.current = {}
        self.appearances = []
        self.alerts = 0
        self.false_alerts = 0
        self.sent = []
        self.pub = SimpleNamespace(publish=self.sent.append)
        self.logger = FakeLogger()

    def get_logger(self):
        return self.logger


def appearance(start, last, detected_at=None):
    return dict(person=1, start=start, last=last, detected_at=detected_at)


def truth(stamp, *people):
    return msg(dict(stamp=stamp, people=[dict(person=i, x=x, y=y, visible=v)
                                         for i, x, y, v in people]))


def test_report_with_no_appearances_has_no_mean_delay():
    # Arrange
    ev = FakeEvaluator()
    # Act
    ev.report()
    # Assert: empty input must not divide by zero
    res = json.loads(ev.sent[0].data)
    assert res == dict(people_seen=0, people_detected=0, alerts=0, false_alerts=0,
                       mean_delay_s=None)


@pytest.mark.parametrize('last, seen', [(10.9, 0), (11.0, 1)])
def test_report_counts_a_person_after_one_second_visible(last, seen):
    # Arrange: visible 10.0 -> last, the 1.0 s limit is inclusive
    ev = FakeEvaluator()
    ev.appearances = [appearance(10.0, last)]
    # Act
    ev.report(publish=False)
    # Assert
    assert 'Evaluation: 0/%d people detected' % seen in ev.logger.lines[0][1]


def test_report_mean_delay_and_detection_rate():
    # Arrange: two seen people, one detected after 2 s, one never; a short glimpse is ignored
    ev = FakeEvaluator()
    ev.appearances = [appearance(0.0, 10.0, detected_at=2.0), appearance(0.0, 10.0),
                      appearance(5.0, 5.5, detected_at=5.2)]
    ev.alerts = 3
    # Act
    ev.report()
    # Assert
    res = json.loads(ev.sent[0].data)
    assert (res['people_seen'], res['people_detected'], res['alerts']) == (2, 1, 3)
    assert res['mean_delay_s'] == 2.0


def test_on_truth_starts_one_appearance_per_visible_person():
    # Arrange
    ev = FakeEvaluator()
    # Act
    ev.on_truth(truth(1.0, (1, 0.0, 0.0, True), (2, 5.0, 5.0, False)))
    ev.on_truth(truth(2.0, (1, 0.0, 0.0, True)))
    # Assert: person 2 was never visible, person 1 is one appearance from 1.0 to 2.0
    assert [(a['person'], a['start'], a['last']) for a in ev.appearances] == [(1, 1.0, 2.0)]


@pytest.mark.parametrize('gap, forgotten', [(2.0, False), (2.1, True)])
def test_on_truth_forgets_a_person_out_of_view_for_more_than_two_seconds(gap, forgotten):
    # Arrange
    ev = FakeEvaluator()
    ev.on_truth(truth(10.0, (1, 0.0, 0.0, True)))
    # Act
    ev.on_truth(truth(10.0 + gap, (1, 0.0, 0.0, False)))
    # Assert
    assert (1 not in ev.current) is forgotten


def test_on_truth_new_sighting_after_a_gap_is_a_new_appearance():
    # Arrange
    ev = FakeEvaluator()
    ev.on_truth(truth(10.0, (1, 0.0, 0.0, True)))
    ev.on_truth(truth(13.0, (1, 0.0, 0.0, False)))
    # Act
    ev.on_truth(truth(14.0, (1, 0.0, 0.0, True)))
    # Assert
    assert len(ev.appearances) == 2


@pytest.mark.parametrize('dist, false_alerts', [(FALSE_M, 0), (FALSE_M + 0.01, 1)])
def test_on_alert_false_alert_boundary(dist, false_alerts):
    # Arrange: a person at the origin; exactly FALSE_M away still counts as near
    ev = FakeEvaluator()
    ev.truth = [dict(person=1, x=0.0, y=0.0, visible=True)]
    # Act
    ev.on_alert(msg(dict(event=1, x=dist, y=0.0)))
    # Assert
    assert (ev.alerts, ev.false_alerts) == (1, false_alerts)


def test_on_alert_with_nobody_in_the_simulation_is_false():
    # Arrange
    ev = FakeEvaluator()
    # Act
    ev.on_alert(msg(dict(event=4, x=1.0, y=1.0)))
    # Assert
    assert ev.false_alerts == 1
    assert ev.logger.lines[0][0] == 'warn'


def test_publish_tracks_carries_what_the_operator_alert_list_shows():
    # Arrange
    sent, markers = [], []
    tr = SimpleNamespace(pos=(1.0, 3.0), event=7, id=4, state='new', last_fresh=99.5,
                         life='static')
    node = SimpleNamespace(
        relative=lambda t, robot: DetectorNode.relative(None, t, robot),
        detector=SimpleNamespace(confirmed_tracks=lambda: [tr]),
        tracks_pub=SimpleNamespace(publish=sent.append),
        marker_pub=SimpleNamespace(publish=markers.append),
        markers=lambda robot, tracks: ('markers', tracks))
    # Act
    DetectorNode.publish_tracks(node, (1.0, 1.0, 0.0), SimpleNamespace(stamp=Time(sec=100)))
    # Assert: ID, distance, bearing, time of the last fresh return and held/moving
    data = json.loads(sent[0].data)
    assert data['stamp'] == 100.0
    assert data['tracks'] == [dict(track=4, event=7, x=1.0, y=3.0, distance=2.0, state='new',
                                   bearing_deg=90.0, last_seen=99.5, motion='static')]
