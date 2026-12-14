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
from python_qt_binding.QtWidgets import QApplication  # noqa: E402
from rclpy.time import Time  # noqa: E402
from rigsa_alpha import operator_panel  # noqa: E402
from rigsa_alpha.common import make_tf, yaw_quat  # noqa: E402
from rigsa_alpha.event_store import EventStore  # noqa: E402
from rigsa_alpha.operator_panel import OperatorPanel  # noqa: E402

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
