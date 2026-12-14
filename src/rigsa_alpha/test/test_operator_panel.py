"""Operator panel: alert display, acknowledge buttons, footers and the event table.

Runs the real Qt widgets with the offscreen platform (no display) on a fake ROS node and a
temporary SQLite event store. Skipped where Qt (python_qt_binding) is not installed.
"""
import json
import math
import os
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('rclpy')
pytest.importorskip('python_qt_binding.QtWidgets')
import rclpy  # noqa: E402
from python_qt_binding.QtCore import Qt  # noqa: E402
from python_qt_binding.QtTest import QTest  # noqa: E402
from python_qt_binding.QtWidgets import QApplication  # noqa: E402
from rclpy.time import Time  # noqa: E402
from rigsa_alpha import operator_panel  # noqa: E402
from rigsa_alpha.common import make_tf, yaw_quat  # noqa: E402
from rigsa_alpha.event_store import BufferedWriter, EventStore  # noqa: E402
from rigsa_alpha.operator_panel import OperatorPanel  # noqa: E402
from rigsa_alpha.route_plot import TRACK_COLORS  # noqa: E402
from rigsa_alpha.track_paths import FADE_S, PathRecorder  # noqa: E402

T0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture(scope='session')
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def store(tmp_path):
    s = EventStore('host=127.0.0.1 port=1 connect_timeout=1', str(tmp_path / 'events.db'))
    assert s.backend == 'sqlite'
    yield s
    s.close()


@pytest.fixture
def panel(qapp, store, monkeypatch):
    monkeypatch.setattr(QApplication, 'beep', staticmethod(lambda: None))
    published = []
    node = SimpleNamespace(
        create_publisher=lambda *a, **k: SimpleNamespace(publish=published.append),
        create_subscription=lambda *a, **k: None)
    p = OperatorPanel(node, store, 'alice')
    p.published = published
    yield p
    p.close()


def msg(payload):
    return SimpleNamespace(data=payload if isinstance(payload, str) else json.dumps(payload))


def alert(event=1, track='P1', **kw):
    a = dict(event=event, track=track, distance=3.14, direction='20° left', time='12:00:00')
    a.update(kw)
    return a


def db_alert(event, track='P1', position=True):
    a = dict(event=event, track=track, stamp=T0.isoformat(), n_points=9, robot_x=0.0,
             robot_y=0.5, robot_yaw=0.1, source='radar')
    if position:
        a.update(x=2.5, y=-1.0, distance=3.1, bearing_deg=-20.0)
    return a


def test_radar_plot_aligns_map_track_with_radar_heading_and_clears_stale_data(panel):
    stamp = Time(seconds=2)
    pose = make_tf(stamp.to_msg(), 'map', 'radar_link', (10, 20, 0), yaw_quat(math.pi / 2))
    panel.tf_buffer.set_transform_static(pose, 'test')
    panel.on_radar(None)
    panel.on_tracks(msg(dict(stamp=2.0, tracks=[
        dict(track='P1', event=7, x=9.0, y=23.0, state='new')])))
    panel.on_alert(msg(alert(event=7)))
    now = time.monotonic()
    panel.refresh_plot(now)

    plot = panel.radar_plot
    (forward, left, track, event, _), = plot.tracks
    assert (forward, left) == pytest.approx((3.0, 1.0))
    assert (track, event) == ('P1', plot.active_event)
    assert plot.pixel(forward, left).x() < plot.pixel(0, 0).x()
    assert plot.pixel(forward, left).y() < plot.pixel(0, 0).y()

    panel.refresh_plot(now + 3.1)
    assert plot.status == 'Radar data stale'
    assert not plot.tracks


# --------------------------------------------------------------------------- start up

def test_panel_starts_with_no_alert_and_disabled_buttons(panel):
    # Arrange / Act: constructed by the fixture
    # Assert
    assert panel.alert_title.text() == 'No active alerts'
    assert panel.alert_detail.text() == 'Waiting for the radar…'
    assert panel.alert_time.text() == ''
    assert not panel.ack_btn.isEnabled()
    assert not panel.fa_btn.isEnabled()


def test_panel_starts_with_the_footers_showing_no_data(panel):
    # Arrange / Act / Assert
    assert 'No data from the robot' in panel.footer.text()
    assert 'Event log not running' in panel.db_footer.text()


# ----------------------------------------------------------------------------- on_alert

def test_on_alert_shows_the_new_alert_and_enables_the_buttons(panel):
    # Arrange / Act
    panel.on_alert(msg(alert(event=4, track='P3')))
    # Assert
    assert panel.current['status'] == 'new'
    assert 'Person detected' in panel.alert_title.text()
    assert panel.alert_detail.text() == 'P3 · 3.1 m · 20° left'
    assert panel.alert_time.text() == '12:00:00'
    assert panel.ack_btn.isEnabled() and panel.fa_btn.isEnabled()


def test_on_alert_without_a_position_says_so(panel):
    # Arrange / Act
    panel.on_alert(msg(alert(distance=None, direction=None)))
    # Assert
    assert panel.alert_detail.text() == 'P1 · position unknown'


def test_on_alert_with_a_distance_but_no_direction_says_position_unknown(panel):
    # Arrange / Act: both are needed to show the position
    panel.on_alert(msg(alert(direction='')))
    # Assert
    assert panel.alert_detail.text() == 'P1 · position unknown'


def test_on_alert_ignores_text_that_is_not_json(panel):
    # Arrange / Act
    panel.on_alert(msg('{broken'))
    # Assert
    assert panel.current is None


def test_on_alert_replaces_the_previous_alert(panel):
    # Arrange
    panel.on_alert(msg(alert(event=1)))
    panel.handle('ack')
    # Act
    panel.on_alert(msg(alert(event=2, track='P2')))
    # Assert
    assert panel.current['event'] == 2 and panel.current['status'] == 'new'
    assert panel.ack_btn.isEnabled()


# -------------------------------------------------------------------------------- handle

@pytest.mark.parametrize('action, title', [('ack', 'Acknowledged'),
                                           ('false_alarm', 'Marked as false alarm')])
def test_handle_publishes_the_operator_action_and_closes_the_alert(panel, action, title):
    # Arrange
    panel.on_alert(msg(alert(event=7)))
    # Act
    panel.handle(action)
    # Assert
    (sent,) = panel.published
    assert json.loads(sent.data) == dict(event=7, action=action, operator='alice')
    assert panel.current['status'] == action
    assert panel.alert_title.text() == title
    assert not panel.ack_btn.isEnabled() and not panel.fa_btn.isEnabled()


def test_handle_without_an_alert_does_nothing(panel):
    # Arrange / Act
    panel.handle('ack')
    # Assert
    assert panel.published == []


def test_handle_an_alert_that_was_already_handled_does_nothing(panel):
    # Arrange
    panel.on_alert(msg(alert()))
    panel.handle('ack')
    # Act
    panel.handle('false_alarm')
    # Assert: only the first action was sent
    assert len(panel.published) == 1
    assert panel.current['status'] == 'ack'


def test_clicking_the_buttons_sends_ack_and_false_alarm(panel):
    # Arrange
    panel.on_alert(msg(alert(event=1)))
    panel.ack_btn.click()
    panel.on_alert(msg(alert(event=2)))
    # Act
    panel.fa_btn.click()
    # Assert
    assert [json.loads(m.data)['action'] for m in panel.published] == ['ack', 'false_alarm']


# --------------------------------------------------------------------------------- on_ack

def test_on_ack_from_another_operator_closes_the_matching_alert(panel):
    # Arrange
    panel.on_alert(msg(alert(event=5)))
    # Act
    panel.on_ack(msg(dict(event=5, action='false_alarm', operator='bob')))
    # Assert
    assert panel.current['status'] == 'false_alarm'
    assert not panel.ack_btn.isEnabled()
    assert panel.published == []


def test_on_ack_without_an_action_defaults_to_ack(panel):
    # Arrange
    panel.on_alert(msg(alert(event=5)))
    # Act
    panel.on_ack(msg(dict(event=5)))
    # Assert
    assert panel.current['status'] == 'ack'


def test_on_ack_for_a_different_event_is_ignored(panel):
    # Arrange
    panel.on_alert(msg(alert(event=5)))
    # Act
    panel.on_ack(msg(dict(event=6, action='ack')))
    # Assert
    assert panel.current['status'] == 'new'


def test_on_ack_does_not_overwrite_an_alert_that_was_already_handled(panel):
    # Arrange
    panel.on_alert(msg(alert(event=5)))
    panel.handle('ack')
    # Act
    panel.on_ack(msg(dict(event=5, action='false_alarm')))
    # Assert
    assert panel.current['status'] == 'ack'


def test_on_ack_with_no_alert_or_bad_json_is_ignored(panel):
    # Arrange / Act
    panel.on_ack(msg(dict(event=1, action='ack')))
    panel.on_ack(msg('nope'))
    # Assert
    assert panel.current is None


# ------------------------------------------------------------------------ status callbacks

def test_on_status_stores_the_robot_status_and_the_time(panel):
    # Arrange
    before = time.monotonic()
    # Act
    panel.on_status(msg(dict(robot='B2 sim', height_m=0.5)))
    # Assert
    assert panel.status == dict(robot='B2 sim', height_m=0.5)
    assert panel.last_status >= before


def test_on_status_with_bad_json_keeps_the_old_time(panel):
    # Arrange
    panel.on_status(msg(dict(robot='B2')))
    first = panel.last_status
    # Act
    panel.on_status(msg('nope'))
    # Assert
    assert panel.last_status == first and panel.status == dict(robot='B2')


def test_radar_pose_warning_persists_until_recovery(panel):
    panel.show()
    panel.on_status(msg(dict(robot='B2 sim')))
    robot_time = panel.last_status

    warning = 'Radar degraded: no stamped B2 pose, detection paused'
    panel.on_status(msg(dict(radar_status=warning, radar_degraded=True)))
    assert panel.radar_status.isVisible()
    assert panel.radar_status.text() == warning
    assert '#8d6e00' in panel.radar_status.styleSheet()
    assert 'bold' in panel.radar_status.styleSheet()
    assert panel.last_status == robot_time

    panel.on_status(msg(dict(robot='B2 sim')))
    panel.refresh_footer()
    assert panel.radar_status.text() == warning

    recovery = 'Radar recovered: stamped poses restored after 1.0 s (2 fallback clouds)'
    panel.on_status(msg(dict(radar_status=recovery, radar_degraded=False)))
    assert panel.radar_status.text() == recovery
    assert '#8d6e00' not in panel.radar_status.styleSheet()


def test_on_log_status_stores_the_log_status(panel):
    # Arrange / Act
    panel.on_log_status(msg(dict(ok=True, run=3)))
    # Assert
    assert panel.log == dict(ok=True, run=3)
    assert panel.last_log > 0


def test_on_log_status_with_bad_json_is_ignored(panel):
    # Arrange / Act
    panel.on_log_status(msg('nope'))
    # Assert
    assert panel.log == {} and panel.last_log == 0.0


def test_on_radar_counts_messages(panel):
    # Arrange / Act
    panel.on_radar(None)
    panel.on_radar(None)
    # Assert
    assert panel.radar_msgs == 2


# ----------------------------------------------------------------------- refresh_footer

def test_footer_shows_the_robot_while_its_status_is_fresh(panel):
    # Arrange
    panel.on_status(msg(dict(robot='B2 sim')))
    # Act
    panel.refresh_footer()
    # Assert
    assert 'Robot: B2 sim' in panel.footer.text()


def test_footer_robot_with_no_data_status_counts_as_no_data(panel):
    # Arrange
    panel.on_status(msg(dict(robot='no data')))
    # Act
    panel.refresh_footer()
    # Assert
    assert 'No data from the robot' in panel.footer.text()


def test_footer_robot_status_older_than_three_seconds_counts_as_no_data(panel):
    # Arrange
    panel.on_status(msg(dict(robot='B2 sim')))
    panel.last_status = time.monotonic() - 3.5
    # Act
    panel.refresh_footer()
    # Assert
    assert 'No data from the robot' in panel.footer.text()


def test_footer_radar_rate_is_updated_every_two_seconds(panel):
    # Arrange: 8 messages over the last 4 s
    panel.radar_msgs, panel.radar_t = 8, time.monotonic() - 4.0
    # Act
    panel.refresh_footer()
    # Assert
    assert 'Radar 2 Hz' in panel.footer.text()
    assert panel.radar_msgs == 0


def test_footer_distinguishes_live_radar_frames_from_missing_robot_status(panel):
    panel.radar_t = time.monotonic() - 2.5
    panel.on_radar(None)
    panel.refresh_footer()
    assert 'Radar input active; no robot status' in panel.footer.text()

    panel.radar_t = time.monotonic() - 2.5
    panel.refresh_footer()
    assert 'No data from the robot' in panel.footer.text()


def test_footer_radar_rate_is_kept_until_two_seconds_have_passed(panel):
    # Arrange: boundary, 1 s since the last update
    panel.radar_hz = 10.0
    panel.radar_msgs, panel.radar_t = 3, time.monotonic() - 1.0
    # Act
    panel.refresh_footer()
    # Assert
    assert 'Radar 10 Hz' in panel.footer.text()
    assert panel.radar_msgs == 3


def test_db_footer_postgres_ok_shows_the_alert_count(panel):
    # Arrange
    panel.on_log_status(msg(dict(ok=True, backend='postgres', where='rigsa@db', run=2,
                                 counts=dict(new=2, ack=1))))
    # Act
    panel.refresh_footer()
    # Assert
    text = panel.db_footer.text()
    assert 'PostgreSQL rigsa@db' in text and 'patrol run 2' in text
    assert 'alerts stored: 3' in text


def test_db_footer_sqlite_fallback_is_named(panel):
    # Arrange
    panel.on_log_status(msg(dict(ok=True, backend='sqlite', where='/tmp/e.db', run=1,
                                 counts={})))
    # Act
    panel.refresh_footer()
    # Assert
    assert 'SQLite (fallback)' in panel.db_footer.text()
    assert 'alerts stored: 0' in panel.db_footer.text()


def test_db_footer_unreachable_database_shows_the_error_and_pending_count(panel):
    # Arrange
    panel.on_log_status(msg(dict(ok=False, error='connection refused', pending=4)))
    # Act
    panel.refresh_footer()
    # Assert
    text = panel.db_footer.text()
    assert 'database unreachable (connection refused)' in text
    assert '4 alert(s) waiting' in text


def test_db_footer_old_log_status_counts_as_not_running(panel):
    # Arrange: boundary, status older than 3 s
    panel.on_log_status(msg(dict(ok=True, backend='postgres', where='x', run=1, counts={})))
    panel.last_log = time.monotonic() - 3.5
    # Act
    panel.refresh_footer()
    # Assert
    assert 'Event log not running' in panel.db_footer.text()


# ------------------------------------------------------------------------- reload_table

def fill(store, n, position=True):
    run = store.start_run('test')
    for i in range(1, n + 1):
        store.add_alert(run, db_alert(i, track='P%d' % i, position=position))
    return run


def test_reload_table_shows_the_alerts_of_the_current_run(panel, store):
    # Arrange
    panel.log = dict(run=fill(store, 1))
    # Act
    panel.reload_table()
    # Assert
    assert panel.table.rowCount() == 1
    texts = [panel.table.item(0, c).text() for c in range(4)]
    assert texts[0].startswith('#1  ')
    assert texts[1:] == ['P1', '3.1 m', 'NEW']


def test_reload_table_lists_the_newest_alert_first(panel, store):
    # Arrange
    panel.log = dict(run=fill(store, 3))
    # Act
    panel.reload_table()
    # Assert
    assert [panel.table.item(r, 1).text() for r in range(3)] == ['P3', 'P2', 'P1']


def test_saved_event_location_follows_selected_event_when_an_alert_arrives(panel, store):
    run = store.start_run('sim')
    first = db_alert(1)
    first.update(robot_x=-4.0, robot_y=-0.5, robot_yaw=0.0, x=-1.0, y=0.5)
    second = db_alert(2, track='P2')
    second.update(robot_x=4.0, robot_y=0.5, robot_yaw=math.pi, x=1.0, y=-0.5)
    store.add_alert(run, first)
    panel.reload_table()
    panel.table.selectRow(0)
    store.add_alert(run, second)
    panel.reload_table()
    assert 'Robot: x -4.00 m, y -0.50 m, heading 0°' in panel.event_location.text()
    assert 'Estimated person: x -1.00 m, y 0.50 m' in panel.event_location.text()

    panel.table.selectRow(0)
    assert 'Robot: x 4.00 m, y 0.50 m, heading 180°' in panel.event_location.text()
    assert 'Estimated person: x 1.00 m, y -0.50 m' in panel.event_location.text()


def test_real_b2_pins_saved_events_on_the_live_map_without_a_route(qapp, store, monkeypatch):
    monkeypatch.setattr(QApplication, 'beep', staticmethod(lambda: None))
    node = SimpleNamespace(
        create_publisher=lambda *a, **k: SimpleNamespace(publish=lambda m: None),
        create_subscription=lambda *a, **k: None,
        get_clock=lambda: SimpleNamespace(now=lambda: Time(seconds=100)))
    live = OperatorPanel(node, store, 'alice', real_b2=True)
    try:
        assert live.route_epoch is None
        run = store.start_run('real_b2')
        first = db_alert(1)
        first.update(x=-0.44, y=0.70)
        second = db_alert(2, track='P2')
        second.update(x=-0.41, y=0.98)
        store.add_alert(run, first)
        store.add_alert(run, second)
        live.reload_table()

        pins = {event: (px, py) for _, event, _, _, _, px, py in live.route_plot.events}
        assert pins == {1: pytest.approx((-0.44, 0.70)), 2: pytest.approx((-0.41, 0.98))}
        assert live.route_plot.selected_event is not None
    finally:
        live.close()


def test_real_b2_alert_pins_leave_the_map_after_their_ttl_but_the_selected_one_stays(
        qapp, store, monkeypatch):
    # Arrange: two saved alerts at T0, pins kept for 30 s
    monkeypatch.setattr(QApplication, 'beep', staticmethod(lambda: None))
    node = SimpleNamespace(
        create_publisher=lambda *a, **k: SimpleNamespace(publish=lambda m: None),
        create_subscription=lambda *a, **k: None,
        get_clock=lambda: SimpleNamespace(now=lambda: Time(seconds=100)))
    live = OperatorPanel(node, store, 'alice', real_b2=True, pin_ttl_s=30.0)
    try:
        run = store.start_run('real_b2')
        store.add_alert(run, db_alert(1))
        store.add_alert(run, db_alert(2, track='P2'))
        monkeypatch.setattr(operator_panel.time, 'time', lambda: T0.timestamp() + 10.0)
        live.reload_table()
        assert {e for _, e, *_ in live.route_plot.events} == {1, 2}
        # Act: a minute later, with the first table row selected
        monkeypatch.setattr(operator_panel.time, 'time', lambda: T0.timestamp() + 60.0)
        live.table.selectRow(0)
        selected = live.history_rows[0]
        live.refresh_route_events(selected)
        # Assert: only the selected event keeps its pin; the table still lists both
        assert [e for _, e, *_ in live.route_plot.events] == [selected[2]]
        assert len(live.history_rows) == 2
    finally:
        live.close()


def test_real_b2_status_names_a_missing_radar_mount_until_it_is_published(qapp, store):
    # Arrange: fresh odometry, no base_link -> radar_link (RADAR_MOUNT forgotten)
    node = SimpleNamespace(
        create_publisher=lambda *a, **k: SimpleNamespace(publish=lambda m: None),
        create_subscription=lambda *a, **k: None,
        get_clock=lambda: SimpleNamespace(now=lambda: Time(seconds=100)))
    live = OperatorPanel(node, store, 'alice', real_b2=True, continuous=True)
    now = Time(seconds=100).nanoseconds
    live.live_pose_ns = now
    try:
        # Act / Assert
        live.refresh_live_controls(now)
        assert 'No radar mount' in live.scan_status.text()
        live.tf_buffer.set_transform_static(
            make_tf(Time(seconds=99).to_msg(), 'base_link', 'radar_link', (0.34, 0.0, 0.3)),
            'test')
        live.refresh_live_controls(now)
        assert live.scan_status.text() == 'Waiting for time-aligned radar'
    finally:
        live.close()


@pytest.mark.parametrize('action, display', [('ack', 'ACK'), ('false_alarm', 'FALSE ALARM')])
def test_selected_older_alert_is_handled_without_changing_latest(panel, store, action, display):
    run = fill(store, 2)
    panel.on_log_status(msg(dict(run=run)))
    panel.on_alert(msg(alert(event=2, track='P2')))
    panel.reload_table()
    panel.table.selectRow(1)
    assert 'Selected event: #1' in panel.action_target_label.text()
    button = panel.ack_btn if action == 'ack' else panel.fa_btn
    button.click()
    sent = json.loads(panel.published[0].data)
    assert sent == dict(event=1, run=run, action=action, operator='alice')
    assert panel.current['event'] == 2 and panel.current['status'] == 'new'
    assert not button.isEnabled()

    store.add_action(run, sent['event'], sent['action'], sent['operator'])
    panel.reload_table()
    assert panel.table.item(1, 3).text() == display
    assert panel.table.item(0, 3).text() == 'NEW'
    panel.table.clearSelection()
    assert 'Latest alert: #2' in panel.action_target_label.text()
    assert button.isEnabled()


def test_reload_table_alert_without_a_position_says_no_position(panel, store):
    # Arrange
    panel.log = dict(run=fill(store, 1, position=False))
    # Act
    panel.reload_table()
    # Assert
    assert panel.table.item(0, 2).text() == 'no position'
    assert 'Estimated person: unknown' in panel.event_location.text()


def test_reload_table_shows_the_status_after_an_operator_action(panel, store):
    # Arrange
    run = fill(store, 1)
    store.add_action(run, 1, 'false_alarm', 'alice')
    panel.log = dict(run=run)
    # Act
    panel.reload_table()
    # Assert
    assert panel.table.item(0, 3).text() == 'FALSE ALARM'


def test_reload_table_shows_at_most_twelve_rows(panel, store):
    # Arrange: boundary, 13 alerts stored
    panel.log = dict(run=fill(store, 13))
    # Act
    panel.reload_table()
    # Assert
    assert panel.table.rowCount() == 12


def test_reload_table_with_no_alerts_is_empty(panel):
    # Arrange / Act
    panel.reload_table()
    # Assert
    assert panel.table.rowCount() == 0


def test_reload_table_keeps_the_old_rows_when_the_database_fails(panel, store):
    # Arrange
    panel.log = dict(run=fill(store, 2))
    panel.reload_table()
    store.close()
    # Act: the closed connection raises inside, which the panel must swallow
    panel.reload_table()
    # Assert
    assert panel.table.rowCount() == 2


# -------------------------------------------------------------------------------- spin

def test_spin_processes_ros_and_refreshes_the_display_at_most_every_half_second(
        panel, monkeypatch):
    # Arrange
    spins, reloads = [], []
    monkeypatch.setattr(rclpy, 'spin_once', lambda node, timeout_sec: spins.append(timeout_sec))
    monkeypatch.setattr(panel, 'reload_table', lambda: reloads.append(1))
    # Act
    panel.spin()
    panel.spin()
    # Assert: ROS runs every call, the display refresh only on the first
    assert spins == [0, 0]
    assert reloads == [1]


def test_spin_refreshes_again_after_half_a_second(panel, monkeypatch):
    # Arrange
    reloads = []
    monkeypatch.setattr(rclpy, 'spin_once', lambda node, timeout_sec: None)
    monkeypatch.setattr(panel, 'reload_table', lambda: reloads.append(1))
    panel.spin()
    panel.last_reload = time.monotonic() - 0.6
    # Act
    panel.spin()
    # Assert
    assert reloads == [1, 1]


def test_style_has_a_colour_and_title_for_every_alert_state():
    # Arrange / Act / Assert: show_alert looks up the state in STYLE, the table in STATUS_*
    assert set(operator_panel.STYLE) == {'new', 'ack', 'false_alarm', 'none'}
    assert set(operator_panel.STATUS_TEXT) == set(operator_panel.STATUS_COLOR) == {
        'new', 'ack', 'false_alarm'}


def test_map_labels_keep_the_selected_alert_then_live_people_and_skip_overlapping_others(qapp):
    # Arrange: '#1' sits on the selected 'Person #2' label; old alert '#3' sits on live person P3
    from python_qt_binding.QtCore import QPointF
    from python_qt_binding.QtGui import QImage, QPainter
    from rigsa_alpha.route_plot import KEEP, OTHER, TRACK, RoutePlot
    image = QImage(300, 300, QImage.Format_ARGB32)
    painter = QPainter(image)
    drawn = []
    recorder = SimpleNamespace(
        fontMetrics=painter.fontMetrics, setPen=painter.setPen, setBrush=painter.setBrush,
        drawRoundedRect=painter.drawRoundedRect,
        drawText=lambda anchor, text: drawn.append(text))
    labels = [('#1', QPointF(52, 100), '#b68ca9', OTHER),
              ('#3', QPointF(202, 152), '#b68ca9', OTHER),
              ('Person #2', QPointF(50, 98), '#f4a1d7', KEEP),
              ('P3 · 2.0 m', QPointF(200, 150), '#5aa9ff', TRACK),
              ('#4', QPointF(60, 260), '#b68ca9', OTHER)]
    # Act
    try:
        RoutePlot.draw_labels(recorder, labels)
    finally:
        painter.end()
    # Assert
    assert drawn == ['Person #2', 'P3 · 2.0 m', '#4']


# ------------------------------------------------------------------------ alerts view

def track_row(event, track='P1', **kw):
    row = dict(track=track, event=event, x=1.0, y=2.0, distance=3.0, bearing_deg=10.0,
               state='new', last_seen=5.0, motion='moving')
    row.update(kw)
    return row


def alert_rows(panel):
    table = panel.alerts.table
    return [[table.item(i, j).text() for j in range(6)] for i in range(table.rowCount())]


def test_alerts_view_lists_live_people_and_acknowledging_a_row_publishes_the_ack(panel):
    rows = [track_row(1), track_row(2, 'P2', motion='static')]
    panel.on_tracks(msg(dict(stamp=5.5, tracks=rows)))
    panel.on_alert(msg(alert(event=2, track='P2')))
    panel.alerts.refresh(time.monotonic())
    assert alert_rows(panel) == [['P1', '3.0 m', '10° left', '0.5 s ago', 'Moving', 'NEW'],
                                 ['P2', '3.0 m', '10° left', '0.5 s ago', 'Held', 'NEW']]

    panel.alerts.table.selectRow(1)
    panel.alerts.ack_button.click()
    assert [json.loads(m.data) for m in panel.published] == [
        dict(event=2, action='ack', operator='alice')]
    assert [r[5] for r in alert_rows(panel)] == ['NEW', 'Acknowledged']
    # The big alert card follows, and the ack survives the detector still reporting 'new'.
    assert panel.current['status'] == 'ack'
    panel.on_tracks(msg(dict(stamp=6.0, tracks=[track_row(1), track_row(2, 'P2')])))
    panel.alerts.refresh(time.monotonic())
    assert [r[5] for r in alert_rows(panel)] == ['NEW', 'Acknowledged']


def test_ack_all_acknowledges_every_open_person_once(panel):
    panel.on_tracks(msg(dict(stamp=5.5, tracks=[track_row(1), track_row(2, 'P2'),
                                                track_row(3, 'P3', state='ack')])))
    panel.alerts.refresh(time.monotonic())
    panel.alerts.ack_all_button.click()
    assert [json.loads(m.data)['event'] for m in panel.published] == [1, 2]
    assert not panel.alerts.ack_all_button.isEnabled()


def test_big_card_buttons_and_other_operators_update_the_alert_list(panel):
    panel.on_tracks(msg(dict(stamp=5.5, tracks=[track_row(1), track_row(2, 'P2')])))
    panel.on_alert(msg(alert(event=1, track='P1')))
    panel.ack_btn.click()
    panel.log = dict(run=3)
    panel.on_ack(msg(dict(event=2, action='false_alarm', run=3)))
    panel.alerts.refresh(time.monotonic())
    assert [r[5] for r in alert_rows(panel)] == ['Acknowledged', 'False alarm']


def test_alert_list_resets_when_the_event_log_starts_a_new_run(panel):
    panel.on_log_status(msg(dict(ok=True, backend='sqlite', where='x', run=1, counts={})))
    panel.on_tracks(msg(dict(stamp=5.5, tracks=[track_row(1, state='ack')])))
    panel.on_log_status(msg(dict(ok=True, backend='sqlite', where='x', run=2, counts={})))
    assert not panel.alerts.handled and panel.alerts.table.rowCount() == 0


def test_a_new_alert_beeps_once_and_the_mute_box_silences_it(qapp, store, monkeypatch):
    beeps = []
    monkeypatch.setattr(QApplication, 'beep', staticmethod(lambda: beeps.append(1)))
    node = SimpleNamespace(create_publisher=lambda *a, **k: SimpleNamespace(publish=print),
                           create_subscription=lambda *a, **k: None)
    p = OperatorPanel(node, store, 'alice')
    try:
        p.on_alert(msg(alert(event=1)))
        p.on_alert(msg(alert(event=1)))
        p.alerts.mute.setChecked(True)
        p.on_alert(msg(alert(event=2)))
        assert beeps == [1]
    finally:
        p.close()


def test_real_b2_panel_has_the_connection_settings_and_alerts_tabs(qapp, store, tmp_path,
                                                                   monkeypatch):
    monkeypatch.setenv('BAG_DIR', str(tmp_path / 'bags'))
    node = SimpleNamespace(create_publisher=lambda *a, **k: SimpleNamespace(publish=print),
                           create_subscription=lambda *a, **k: None,
                           get_clock=lambda: SimpleNamespace(now=lambda: Time(seconds=1)))
    live = OperatorPanel(node, store, 'alice', real_b2=True, b2_root=tmp_path)
    try:
        titles = [live.views.tabText(i) for i in range(live.views.count())]
        assert titles == ['Radar', 'Live B2', 'Recording', 'Connection', 'Settings', 'Alerts']
        assert live.views.currentWidget() is live.route_page
        # With no scripts/b2 the checklist has a red item instead of the panel failing.
        until_cli_failed = time.monotonic() + 5
        while not live.connection.cli_error and time.monotonic() < until_cli_failed:
            QApplication.processEvents()
        assert live.connection.cli_error
        live.refresh_footer()
    finally:
        live.close()


# ------------------------------------------------------------------- new patrol run button

def log_status(run, counts=None, **kw):
    return msg(dict(ok=True, backend='sqlite', where='x', run=run, counts=counts or {}, **kw))


def new_run_requests(panel):
    return [d for d in (json.loads(m.data) for m in panel.published) if 'from_run' in d]


def test_new_run_button_asks_first_then_publishes_and_waits_for_the_run_to_change(
        panel, monkeypatch):
    # Arrange: no event log yet, then run 1 reports
    panel.refresh_footer()
    assert not panel.new_run_btn.isEnabled()
    panel.on_log_status(log_status(1))
    panel.refresh_footer()
    assert panel.new_run_btn.isEnabled()
    # Act: the operator cancels, then confirms
    monkeypatch.setattr(panel, 'confirm_new_run', lambda: False)
    panel.new_run_btn.click()
    assert new_run_requests(panel) == []
    monkeypatch.setattr(panel, 'confirm_new_run', lambda: True)
    panel.new_run_btn.click()
    # Assert: one request, the button is off until the event log answers with run 2
    assert new_run_requests(panel) == [dict(operator='alice', from_run=1)]
    assert not panel.new_run_btn.isEnabled()
    panel.on_log_status(log_status(2))
    panel.refresh_footer()
    assert panel.new_run_btn.isEnabled()
    assert 'patrol run 2' in panel.db_footer.text()


def test_new_run_dialog_says_what_is_cleared_and_what_is_kept_and_warns_about_new_alerts(panel):
    # Arrange
    panel.on_log_status(log_status(4, counts=dict(new=2, ack=1)))
    # Act
    box = panel.new_run_dialog()
    text = box.informativeText()
    # Assert
    assert box.text() == 'Start patrol run 5?'
    assert '2 alert(s) of run 4 are still unacknowledged' in text
    assert 'obstacle map' in text and 'odometry trail' in text and 'detector' in text
    assert 'person trails' in text and 'alert pins' in text and 'stay in the event log' in text
    panel.on_log_status(log_status(4, counts=dict(ack=3)))
    assert 'unacknowledged' not in panel.new_run_dialog().informativeText()


def test_new_run_is_not_offered_while_the_event_log_is_silent_or_down(panel, monkeypatch):
    # Arrange
    asked = []
    monkeypatch.setattr(panel, 'confirm_new_run', lambda: asked.append(1) or True)
    panel.on_log_status(msg(dict(ok=False, backend='sqlite', where='x', run=1, pending=2)))
    # Act
    panel.refresh_footer()
    panel.request_new_run()
    # Assert
    assert not panel.new_run_btn.isEnabled() and not asked and new_run_requests(panel) == []


def test_a_new_run_that_never_starts_is_reported(panel, monkeypatch):
    # Arrange
    panel.on_log_status(log_status(1))
    monkeypatch.setattr(panel, 'confirm_new_run', lambda: True)
    panel.request_new_run()
    # Act: the event log stays silent past the deadline
    panel.new_run_wait = (1, time.monotonic() - 1.0)
    panel.refresh_footer()
    # Assert
    assert not panel.run_note.isHidden() and 'run 1 continues' in panel.run_note.text()
    # and a refusal the logger reports is shown the same way
    panel.on_log_status(log_status(1, run_error='New patrol run refused: unreachable'))
    assert panel.run_note.text() == 'New patrol run refused: unreachable'
    assert panel.new_run_wait is None


def test_a_new_run_clears_trails_and_pins_but_not_the_obstacles_or_the_odometry(panel, store):
    # Arrange: run 1 with two alerts on the map, a live person's trail, obstacles and odometry
    run = fill(store, 2)
    panel.on_log_status(log_status(run, counts=dict(new=2)))
    panel.route_epoch = 0     # a route started at time 0: every saved alert gets a pin
    panel.reload_table()
    for k in range(5):
        panel.on_tracks(msg(dict(stamp=5.0 + k, tracks=[track_row(1, x=1.0 + k)])))
    plot = panel.route_plot
    plot.tracks = panel.track_paths.snapshot(time.monotonic(), 3.0)
    plot.obstacles, plot.observed = ((1, 1), (2, 1)), [(0.0, 0.0), (1.0, 1.0)]
    panel.table.selectRow(0)
    assert plot.events and plot.tracks
    # Act: the event log opens run 2
    new = store.start_new_run(run, 'test')
    panel.on_log_status(log_status(new))
    # Assert: pins, trails, selection and the table are gone; obstacles and odometry are not
    assert plot.events == () and plot.tracks == () and plot.selected_event is None
    assert panel.track_paths.tracks == {} and panel.table.rowCount() == 0
    assert plot.obstacles == ((1, 1), (2, 1)) and plot.observed == [(0.0, 0.0), (1.0, 1.0)]
    # the old run keeps its alerts and their NEW status; the new run's alerts appear
    assert [a['status'] for a in store.find_alerts(run_id=run)] == ['new', 'new']
    store.add_alert(new, db_alert(3, track='P3'))
    panel.reload_table()
    assert [panel.table.item(r, 1).text() for r in range(panel.table.rowCount())] == ['P3']


# ------------------------------------------------------------------------- ghost trails

WALK = [(1.0, 2.0, 100.0), (1.5, 2.0, 101.0), (2.0, 2.5, 102.0), None, (8.0, 8.0, 105.0),
        (8.5, 8.0, 106.0)]


def stored_walk(store, run=None, events=2):
    """Run with alerts 1..events; person 1 has a stored path, the others none."""
    run = run or store.start_run('real_b2')
    for i in range(1, events + 1):
        store.add_alert(run, db_alert(i, track='P%d' % i))
    store.set_path(run, 1, WALK)
    return run


def row_center(table, row):
    return table.visualItemRect(table.item(row, 1)).center()


def click_row(panel, row):
    QTest.mouseClick(panel.table.viewport(), Qt.LeftButton, Qt.NoModifier,
                     row_center(panel.table, row))


def test_selecting_an_event_row_shows_its_stored_trail_and_the_next_row_replaces_it(panel, store):
    # Arrange: events 2 (no path) and 1 (a path with a break); newest first in the table
    panel.on_log_status(log_status(stored_walk(store)))
    panel.reload_table()
    plot = panel.route_plot
    assert plot.ghost is None
    # Act
    panel.table.selectRow(1)
    # Assert: the trail of P1 in its colour, ending where the person was last seen
    ghost = plot.ghost
    assert ghost is not None and ghost.label.startswith('P1 · #1 · ')
    assert (ghost.start, ghost.end) == ((1.0, 2.0), (8.5, 8.0))
    assert ghost.color == TRACK_COLORS[0]
    assert 'Trail: 5 points over 6 s' in panel.event_location.text()
    assert not panel.clear_ghost_btn.isHidden()
    # Act: the event without a path
    panel.table.selectRow(0)
    # Assert: nothing to draw, and the panel says so
    assert plot.ghost is None and 'Trail: none stored' in panel.event_location.text()
    assert panel.clear_ghost_btn.isHidden()


def test_the_ghost_trail_stays_until_the_selection_is_cleared_by_click_escape_or_button(
        panel, store, qapp):
    # Arrange
    panel.on_log_status(log_status(stored_walk(store)))
    panel.reload_table()
    panel.show()
    qapp.processEvents()
    plot = panel.route_plot
    # Act / Assert: a click selects; the same row again deselects
    click_row(panel, 1)
    assert plot.ghost is not None and panel.selected_history_row() == 1
    click_row(panel, 1)
    assert plot.ghost is None and panel.selected_history_row() is None
    # Esc on the map
    click_row(panel, 1)
    QTest.keyClick(plot, Qt.Key_Escape)
    assert plot.ghost is None and panel.selected_history_row() is None
    # the Clear control
    click_row(panel, 1)
    panel.clear_ghost_btn.click()
    assert plot.ghost is None and panel.selected_history_row() is None
    # the window shortcut
    click_row(panel, 1)
    panel.esc_shortcut.activated.emit()
    assert plot.ghost is None and panel.clear_ghost_btn.isHidden()
    # and nothing else clears it: reloads, new alerts, time
    click_row(panel, 1)
    store.add_alert(panel.log['run'], db_alert(3, track='P3'))
    panel.reload_table()
    panel.refresh_footer()
    assert plot.ghost is not None and plot.ghost.label.startswith('P1 ')


def test_a_trail_is_redrawn_for_a_person_whose_track_timed_out_and_after_a_panel_restart(
        panel, store, qapp, tmp_path):
    # Arrange: what the event logger does for an alerted person who walks, then is lost
    run = store.start_run('real_b2')
    writer, recorder = BufferedWriter(store, run), PathRecorder()
    writer.submit_alert(dict(event=1, track='P1', stamp=T0.isoformat(), x=1.0, y=2.0,
                             distance=3.0, bearing_deg=0.0, robot_x=0.0, robot_y=0.0,
                             robot_yaw=0.0))
    recorder.begin(1, 1.0, 2.0, T0.timestamp())
    for k in range(1, 21):
        recorder.update([(1, 1.0 + 0.1 * k, 2.0)], T0.timestamp() + 0.1 * k)
        panel.track_paths.update([(1.0 + 0.1 * k, 2.0, 'P1', 1, 'new', 2.0)], 10.0 + 0.1 * k)
        if k % 10 == 0:
            writer.submit_paths(recorder.take_dirty())      # once per second
    assert not writer.paths
    # Act: the track times out of the live map
    gone = 12.0 + FADE_S + 1.0
    assert panel.track_paths.snapshot(gone, 3.0) == ()
    panel.on_log_status(log_status(run))
    panel.reload_table()
    panel.table.selectRow(0)
    # Assert: the whole walk is on the map as a ghost trail, from the DB
    ghost = panel.route_plot.ghost
    assert ghost.start == pytest.approx((1.0, 2.0)) and ghost.end == pytest.approx((3.0, 2.0))
    # Act: a restarted panel (new process, own connection) reading the same database
    again = EventStore('host=127.0.0.1 port=1 connect_timeout=1', store.where, create=False)
    node = SimpleNamespace(create_publisher=lambda *a, **k: SimpleNamespace(publish=print),
                           create_subscription=lambda *a, **k: None)
    restarted = OperatorPanel(node, again, 'alice')
    try:
        restarted.on_log_status(log_status(run))
        restarted.reload_table()
        restarted.table.selectRow(0)
        # Assert
        assert restarted.route_plot.ghost.end == pytest.approx((3.0, 2.0))
    finally:
        restarted.close()
        again.close()


def test_events_of_an_older_run_show_their_trail_too(panel, store):
    # Arrange: run 1 with a trail, then run 2; before the log status names a run, the table lists
    # every run (as it does right after the panel starts)
    old = stored_walk(store, events=1)
    store.start_new_run(old, 'real_b2')
    panel.reload_table()
    # Act
    panel.table.selectRow(0)
    # Assert
    assert panel.table.rowCount() == 1 and panel.route_plot.ghost.end == (8.5, 8.0)
    # and, once run 2 is the current run, a row of run 1 still shows its trail
    panel.clear_ghost()
    panel.on_log_status(log_status(old + 1))
    panel.select_ghost(store.recent_alerts(run_id=old)[0], 'alerts')
    assert panel.route_plot.ghost.start == (1.0, 2.0)


def test_a_new_run_removes_the_ghost_trail_of_the_old_run(panel, store):
    # Arrange
    run = stored_walk(store)
    panel.on_log_status(log_status(run))
    panel.reload_table()
    panel.table.selectRow(1)
    assert panel.route_plot.ghost is not None
    # Act
    panel.on_log_status(log_status(store.start_new_run(run, 'real_b2')))
    # Assert
    assert panel.route_plot.ghost is None and panel.clear_ghost_btn.isHidden()


def test_a_person_in_the_alerts_tab_selects_their_trail_and_it_outlives_the_track(
        panel, store, qapp):
    # Arrange: person 1 is tracked and has a stored trail
    run = stored_walk(store)
    panel.on_log_status(log_status(run))
    panel.reload_table()
    panel.on_tracks(msg(dict(stamp=5.5, tracks=[track_row(1), track_row(2, 'P2')])))
    panel.alerts.refresh(time.monotonic())
    panel.table.selectRow(1)                     # Recent events had a selection
    panel.show()
    panel.views.setCurrentWidget(panel.alerts)
    qapp.processEvents()
    # Act: click person 1 in the Alerts tab
    table = panel.alerts.table
    QTest.mouseClick(table.viewport(), Qt.LeftButton, Qt.NoModifier,
                     row_center(table, 0))
    # Assert: their trail replaces the other selection
    assert panel.route_plot.ghost.label.startswith('P1 · #1')
    assert panel.selected_history_row() is None
    # Act: the person is lost and the list refreshes much later
    panel.on_tracks(msg(dict(stamp=6.0, tracks=[])))
    panel.alerts.refresh(time.monotonic() + 60.0)
    # Assert: the trail is still there; clicking the person again would be impossible, Esc clears
    assert panel.route_plot.ghost is not None
    panel.clear_ghost()
    assert panel.route_plot.ghost is None and panel.alerts.table.rowCount() == 0


def test_clicking_the_selected_person_in_the_alerts_tab_clears_the_trail(panel, store, qapp):
    # Arrange
    run = stored_walk(store)
    panel.on_log_status(log_status(run))
    panel.on_tracks(msg(dict(stamp=5.5, tracks=[track_row(1)])))
    panel.alerts.refresh(time.monotonic())
    panel.show()
    panel.views.setCurrentWidget(panel.alerts)
    qapp.processEvents()
    table = panel.alerts.table
    # Act / Assert
    QTest.mouseClick(table.viewport(), Qt.LeftButton, Qt.NoModifier, row_center(table, 0))
    assert panel.route_plot.ghost is not None
    QTest.mouseClick(table.viewport(), Qt.LeftButton, Qt.NoModifier, row_center(table, 0))
    assert panel.route_plot.ghost is None and not table.selectionModel().selectedRows()


def test_the_trail_of_a_person_still_tracked_grows_while_selected(panel, store):
    # Arrange: person 1 is in the live tracks, their stored trail has two points
    run = stored_walk(store)
    store.set_path(run, 1, WALK[:2])
    panel.on_log_status(log_status(run))
    panel.reload_table()
    panel.on_tracks(msg(dict(stamp=5.5, tracks=[track_row(1)])))
    panel.table.selectRow(1)
    assert panel.route_plot.ghost.end == (1.5, 2.0)
    # Act: the logger stores more; the panel re-reads it on its next ghost refresh
    store.set_path(run, 1, WALK)
    panel.refresh_ghost()
    # Assert
    assert panel.route_plot.ghost.end == (8.5, 8.0)
