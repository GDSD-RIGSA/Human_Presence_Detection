"""Live B2 map: rotation, motion indicator and 3D robot preview.

Runs the real Qt widgets with the offscreen platform. Skipped where Qt is not installed.
"""
import math
import os
import sys
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
pytest.importorskip('rclpy')
pytest.importorskip('python_qt_binding.QtWidgets')
from geometry_msgs.msg import TwistStamped  # noqa: E402
from python_qt_binding.QtCore import QPoint, QPointF, Qt  # noqa: E402
from python_qt_binding.QtGui import QImage, QPainter  # noqa: E402
from python_qt_binding.QtTest import QSignalSpy, QTest  # noqa: E402
from python_qt_binding.QtWidgets import QApplication, QWidget  # noqa: E402
from rclpy.time import Time  # noqa: E402
from rigsa_alpha.common import CLOUD_FIELDS, make_cloud, make_tf, yaw_quat  # noqa: E402
from rigsa_alpha.event_store import EventStore  # noqa: E402
from rigsa_alpha.field_recording import STATE_TOPIC  # noqa: E402
from rigsa_alpha.motion_state import HINT_MOVING, HINT_PARKED, HINT_STANDING  # noqa: E402
from rigsa_alpha.operator_panel import OperatorPanel  # noqa: E402
from rigsa_alpha.robot_view import (COS_EL, SCALE, SIN_EL, STANDING_HEIGHT, WIDTH,  # noqa: E402
                                    Frame, RobotView, Sample)
from rigsa_alpha.route_plot import (HEADING_DEADBAND, MARGIN_X, MARGIN_Y,  # noqa: E402
                                    GhostTrail, RoutePlot, ViewRotation, path_segments)

BACKGROUND = (17, 29, 42)
GOLD = (255, 199, 107)
PINK = (244, 161, 215)
CYAN = (102, 219, 237)
ARROW = (229, 241, 252)


@pytest.fixture(scope='session')
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def plot(qapp):
    widget = RoutePlot()
    widget.live = True
    widget.resize(800, 600)
    widget.follow = False
    widget.center = (2.0, 3.0)
    widget.zoom = 2.0
    yield widget
    widget.close()


def at(widget, x, y):
    return widget.view_transform().point(x, y)


def pixel(image, point):
    color = image.pixelColor(round(point.x()), round(point.y()))
    return color.red(), color.green(), color.blue()


def close(color, expected, tolerance=40):
    return all(abs(a - b) <= tolerance for a, b in zip(color, expected))


def drawn(image, point, expected, tolerance=40):
    """Some pixel within three pixels of point has the colour (shapes are anti-aliased)."""
    x, y = round(point.x()), round(point.y())
    return any(close(pixel(image, QPointF(x + i, y + j)), expected, tolerance)
               for i in range(-3, 4) for j in range(-3, 4))


def heading_up(widget, yaw):
    widget.robot = (widget.center[0], widget.center[1], yaw)
    widget.rotation.set_heading_up(True, yaw)


# ------------------------------------------------------------------------------ transforms

def test_a_path_is_drawn_as_separate_lines_around_its_breaks():
    path = ((0.0, 0.0), (0.5, 0.0), None, (5.0, 5.0), (5.5, 5.0), (6.0, 5.0), None, (9.0, 9.0))
    assert path_segments(path) == [[(0.0, 0.0), (0.5, 0.0)],
                                   [(5.0, 5.0), (5.5, 5.0), (6.0, 5.0)]]
    assert path_segments(((1.0, 1.0),)) == []


def test_north_up_maps_the_view_centre_to_the_widget_centre_and_y_up(plot):
    view = plot.view_transform()
    centre = at(plot, 2.0, 3.0)
    assert (centre.x(), centre.y()) == pytest.approx((400, 300))
    east, north = at(plot, 3.0, 3.0), at(plot, 2.0, 4.0)
    assert (east.x() - 400, east.y() - 300) == pytest.approx((view.scale, 0))
    assert (north.x() - 400, north.y() - 300) == pytest.approx((0, -view.scale))


def test_heading_up_puts_what_is_ahead_of_the_b2_straight_up(plot):
    yaw = math.radians(60)
    heading_up(plot, yaw)
    scale = plot.view_transform().scale
    ahead = at(plot, 2.0 + 1.5 * math.cos(yaw), 3.0 + 1.5 * math.sin(yaw))
    assert (ahead.x(), ahead.y()) == pytest.approx((400, 300 - 1.5 * scale))
    left = at(plot, 2.0 + math.cos(yaw + math.pi / 2), 3.0 + math.sin(yaw + math.pi / 2))
    assert (left.x(), left.y()) == pytest.approx((400 - scale, 300))
    behind = at(plot, 2.0 - math.cos(yaw), 3.0 - math.sin(yaw))
    assert (behind.x(), behind.y()) == pytest.approx((400, 300 + scale))


def test_manual_rotation_turns_the_map_counter_clockwise_in_steps_of_15_degrees(plot):
    scale = plot.view_transform().scale
    plot.rotate_view(6)     # 90 degrees: map +x now points up, map +y points left
    assert math.degrees(plot.view_angle()) == pytest.approx(90)
    x_axis, y_axis = at(plot, 3.0, 3.0), at(plot, 2.0, 4.0)
    assert (x_axis.x(), x_axis.y()) == pytest.approx((400, 300 - scale))
    assert (y_axis.x(), y_axis.y()) == pytest.approx((400 - scale, 300))
    plot.rotate_view(-2)
    assert math.degrees(plot.view_angle()) == pytest.approx(60)
    plot.reset_north()
    assert plot.view_angle() == 0
    assert (at(plot, 3.0, 3.0).x(), at(plot, 3.0, 3.0).y()) == pytest.approx((400 + scale, 300))


def test_screen_points_map_back_to_the_same_world_point_in_any_rotation(plot):
    for turns in (0, 1, 5, -7, 11):
        plot.rotation.manual = turns * math.radians(15)
        view = plot.view_transform()
        screen = view.point(-1.25, 6.5)
        assert view.world(screen.x(), screen.y()) == pytest.approx((-1.25, 6.5))


def test_waypoint_maps_are_never_rotated(qapp):
    waypoint = RoutePlot()
    waypoint.plan = ((0.0, 0.0), (4.0, 1.0))
    waypoint.resize(600, 400)
    waypoint.rotate_view(3)
    assert waypoint.view_angle() == 0
    assert waypoint.view_transform().angle == 0
    waypoint.close()


def test_first_drag_starts_from_followed_pose_even_before_repaint(plot):
    plot.follow = True
    plot.robot = (5.0, -1.0, 0.0)
    plot.rotate_view(6)
    scale = plot.view_transform().scale
    plot.drag = QPoint(400, 300)
    plot.mouseMoveEvent(SimpleNamespace(pos=lambda: QPoint(450, 300),
                                        buttons=lambda: Qt.LeftButton))
    assert not plot.follow
    assert plot.center == pytest.approx((5.0, -1.0 + 50 / scale))


def test_dragging_pans_in_screen_space_in_a_rotated_view(plot):
    scale = plot.view_transform().scale
    assert plot.pan_target(50, 0) == pytest.approx((2.0 - 50 / scale, 3.0))
    assert plot.pan_target(0, 50) == pytest.approx((2.0, 3.0 + 50 / scale))
    plot.rotate_view(6)     # 90 degrees counter-clockwise: screen left is map +y
    assert plot.pan_target(50, 0) == pytest.approx((2.0, 3.0 + 50 / scale))
    assert plot.pan_target(0, 50) == pytest.approx((2.0 + 50 / scale, 3.0))
    heading_up(plot, 0.0)   # facing +x puts +x up, as above
    assert plot.pan_target(50, 0) == pytest.approx((2.0, 3.0 + 50 / scale))


def test_zoom_and_follow_work_in_a_rotated_view(plot):
    plot.follow = True
    plot.robot = (5.0, -1.0, 0.4)
    plot.rotate_view(3)
    plot.zoom = 4.0
    centre = at(plot, 5.0, -1.0)
    assert (centre.x(), centre.y()) == pytest.approx((400, 300))


# ------------------------------------------------------------------------------ heading filter

def test_heading_filter_ignores_jitter_inside_the_dead_band():
    rotation = ViewRotation()
    rotation.set_heading_up(True, 0.3)
    angle = rotation.angle
    for i in range(100):
        jitter = (HEADING_DEADBAND * 0.9) * (1 if i % 2 else -1)
        rotation.track(0.3 + jitter, i * 0.1)
        assert rotation.angle == angle


def test_heading_filter_follows_a_turn_smoothly_and_settles():
    rotation = ViewRotation()
    rotation.set_heading_up(True, 0.0)
    rotation.track(0.0, 0.0)
    target = math.radians(40)
    angles = []
    for i in range(1, 40):
        rotation.track(target, i * 0.1)
        angles.append(rotation.heading)
    assert 0 < angles[0] < target
    assert all(b >= a for a, b in zip(angles, angles[1:]))
    assert max(angles) <= target + 1e-9
    assert angles[-1] == pytest.approx(target, abs=math.radians(0.31))
    assert rotation.angle == pytest.approx(math.pi / 2 - angles[-1])


def test_heading_filter_turns_the_short_way_through_pi():
    rotation = ViewRotation()
    rotation.set_heading_up(True, math.radians(170))
    for i in range(1, 60):
        rotation.track(math.radians(-170), i * 0.1)
    assert rotation.heading == pytest.approx(math.radians(-170), abs=math.radians(0.31))
    rotation = ViewRotation()
    rotation.set_heading_up(True, math.radians(170))
    rotation.track(math.radians(170), 0.0)
    rotation.track(math.radians(-170), 0.1)
    assert abs(rotation.heading) > math.radians(170)    # moved through 180, not through 0


def test_heading_up_waits_for_a_pose_and_manual_steps_leave_it():
    rotation = ViewRotation()
    rotation.manual = math.radians(30)
    rotation.set_heading_up(True)
    assert rotation.angle == pytest.approx(math.radians(30))
    assert rotation.text() == 'Heading up · no B2 pose'
    rotation.track(math.radians(60), 1.0)
    assert rotation.angle == pytest.approx(math.radians(30))     # 90 - 60
    assert rotation.text() == 'B2 heading up'
    rotation.step(1)
    assert not rotation.heading_up
    assert rotation.angle == pytest.approx(math.radians(45))
    assert rotation.text() == 'Rotated 45° ccw'
    rotation.step(-4)
    assert rotation.text() == 'Rotated 15° cw'
    rotation.reset()
    assert rotation.angle == 0 and rotation.text() == 'North up'


def test_manual_angle_wraps_to_plus_minus_180_degrees():
    rotation = ViewRotation()
    for _ in range(13):
        rotation.step(1)
    assert math.degrees(rotation.angle) == pytest.approx(-165)


# ------------------------------------------------------------------------------ drawing

class SpyPainter(QPainter):
    """Records every text drawn, with the painter transform it was drawn under."""

    def __init__(self, device):
        super().__init__(device)
        self.texts = []

    def drawText(self, *args):  # noqa: N802 - Qt override
        text = next(a for a in reversed(args) if isinstance(a, str))
        anchor = args[0] if isinstance(args[0], QPointF) else None
        self.texts.append((text, anchor, self.transform().isIdentity()))
        super().drawText(*args)


def scene(widget):
    """A map with every kind of content, all around the view centre."""
    widget.returns = [(2.0 + 1.0, 3.0 + 0.5)]
    widget.observed = [(2.0, 3.0), (4.0, 3.0)]
    widget.obstacles = [(-4, 0)]     # the 40 cm cell spanning x -1.6..-1.2, y 0..0.4
    widget.events = ((7, 1, 2.0, 3.0, 0.0, 5.5, 3.0),)
    widget.selected_event = 7
    widget.robot = (2.0, 3.0, math.radians(60))


def spy_draw(widget):
    image = QImage(widget.size(), QImage.Format_ARGB32)
    spy = SpyPainter(image)
    widget.draw_map(spy)
    spy.end()
    return spy.texts


@pytest.mark.parametrize('turns', [0, 3, 6, -5, 12])
def test_every_layer_follows_the_rotation(plot, turns):
    scene(plot)
    plot.rotate_view(turns)
    image = plot.grab().toImage()
    assert drawn(image, at(plot, 3.0, 3.5), GOLD)                  # radar return
    assert drawn(image, at(plot, 3.0, 3.0), CYAN)                  # odometry trail
    assert drawn(image, at(plot, 5.5, 3.0), PINK)                  # alert pin
    cell = pixel(image, at(plot, -1.4, 0.2))
    assert cell[0] > BACKGROUND[0] + 20 and cell[0] > cell[2]               # orange cell


def test_adjacent_obstacle_cells_have_no_seam_after_rotation(plot):
    plot.obstacles = ((-4, 0), (-3, 0))
    plot.rotate_view(5)
    image = plot.grab().toImage()
    inside = pixel(image, at(plot, -1.4, 0.2))
    seam = pixel(image, at(plot, -1.2, 0.2))
    assert inside[0] > BACKGROUND[0] + 20
    assert close(seam, inside, tolerance=8)


def test_robot_and_alert_arrows_turn_with_the_view(plot):
    plot.robot = (2.0, 3.0, math.radians(60))
    plot.events = ((7, 1, 4.0, 3.0, 0.0, None, None),)
    plot.selected_event = 7
    heading_up(plot, math.radians(60))
    seen = []
    plot.draw_heading = lambda p, centre, yaw, color: seen.append((color, yaw))
    plot.grab()
    angle = plot.view_angle()
    assert math.degrees(angle) == pytest.approx(30)
    assert seen[0] == ('#e5f1fc', pytest.approx(math.radians(60) + angle))     # straight up
    assert seen[0][1] == pytest.approx(math.pi / 2)
    assert seen[1] == ('#ffc76b', pytest.approx(0.0 + angle))


def test_the_b2_arrow_points_up_in_heading_up_mode(plot):
    yaw = math.radians(60)
    plot.follow = True
    heading_up(plot, yaw)
    image = plot.grab().toImage()
    centre = at(plot, 2.0, 3.0)
    assert drawn(image, centre + QPointF(0, -8), ARROW, 30)


def test_text_stays_upright_and_anchored_to_the_rotated_points(plot):
    scene(plot)
    plot.tracks = (('P1', 1, 'new', 3.2, ((-1.0, 0.0), (0.0, 1.0)), 0.0),)
    plot.rotate_view(5)
    texts = {text: (anchor, upright) for text, anchor, upright in spy_draw(plot)}
    assert all(upright for _, _, upright in spy_draw(plot))
    pin, _ = texts['Person #1']
    expected = at(plot, 5.5, 3.0) + QPointF(10, -7)
    assert (pin.x(), pin.y()) == pytest.approx((expected.x(), expected.y()))
    track, _ = texts['P1 · 3.2 m']
    expected = at(plot, 0.0, 1.0) + QPointF(9, 16)
    assert (track.x(), track.y()) == pytest.approx((expected.x(), expected.y()))
    assert 'B2 at #1' in texts


def test_tick_numbers_only_when_the_map_is_upright_else_a_compass_and_grid_spacing(plot):
    ticks = {str(n) for n in range(-30, 30)}
    north_up = {text for text, *_ in spy_draw(plot)}
    assert north_up & ticks
    assert 'N' not in north_up and not any('grid' in t for t in north_up)
    plot.rotate_view(3)
    rotated = {text for text, *_ in spy_draw(plot)}
    assert not rotated & ticks
    assert {'N', 'E', 'Rotated 45° ccw'} <= rotated
    tick = 5 if plot.view_transform().scale < 35 else 1
    assert f'B2 odometry · metres · grid {tick} m' in rotated


def test_compass_north_points_where_the_map_y_axis_points(plot):
    plot.rotate_view(6)     # map +y points left, +x points up
    spots = {text: anchor for text, anchor, _ in spy_draw(plot) if text in ('N', 'E')}
    centre = QPointF(MARGIN_X + 40, MARGIN_Y + 50)
    assert spots['N'].x() < centre.x() - 20 and abs(spots['N'].y() - centre.y()) < 10
    assert spots['E'].y() < centre.y() - 20 and abs(spots['E'].x() - centre.x()) < 10


def test_compass_is_shown_in_heading_up_mode_even_at_zero_rotation(plot):
    heading_up(plot, math.pi / 2)
    assert plot.view_angle() == pytest.approx(0)
    labels = {text for text, *_ in spy_draw(plot)}
    assert {'N', 'E', 'B2 heading up'} <= labels


# ------------------------------------------------------------------------------ the panel

class Live:
    """A real-B2 panel on a fake node with a settable clock and a record of subscriptions."""

    def __init__(self, panel, clock):
        self.panel, self.clock = panel, clock
        self.x = self.y = 0.0
        self.yaw = 0.0

    def tick(self, seconds, vx=0.0, vy=0.0, wz=0.0, pose=True, velocity=True, hz=20):
        """Advance the clock, publishing the velocity and the integrated pose each step."""
        for _ in range(round(seconds * hz)):
            dt = 1 / hz
            self.clock.ns += round(dt * 1e9)
            self.x += vx * dt
            self.y += vy * dt
            self.yaw += wz * dt
            stamp = Time(nanoseconds=self.clock.ns).to_msg()
            if pose:
                self.panel.tf_buffer.set_transform(make_tf(
                    stamp, 'map', 'base_link', (self.x, self.y, 0.0), yaw_quat(self.yaw)), 'test')
            if velocity:
                msg = TwistStamped()
                msg.header.frame_id = 'map'
                msg.header.stamp = stamp
                msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z = vx, vy, wz
                self.panel.on_base_velocity(msg)
            self.panel.refresh_live_view()

    def cloud(self, tag):
        fields = (*CLOUD_FIELDS, 'clutter_removal')
        stamp = Time(nanoseconds=self.clock.ns).to_msg()
        self.panel.on_radar(make_cloud([[2.0, 0.0, 0.0, 10.0, 0.0, tag]], stamp, fields=fields))

    @property
    def indicator(self):
        return self.panel.route_plot.indicator

    def texts(self):
        ind = self.indicator
        return (ind.title.text(), ind.speed.text(), ind.direction.text(), ind.hint.text())


@pytest.fixture
def live(qapp, tmp_path, monkeypatch, request):
    unitree = getattr(request, 'param', None)
    if unitree is not None:
        monkeypatch.setitem(sys.modules, 'unitree_go', SimpleNamespace() if unitree else None)
        monkeypatch.setitem(sys.modules, 'unitree_go.msg',
                            SimpleNamespace(SportModeState=SimpleNamespace) if unitree else None)
    monkeypatch.setenv('BAG_DIR', str(tmp_path / 'bags'))
    monkeypatch.setattr(QApplication, 'beep', staticmethod(lambda: None))
    store = EventStore('host=127.0.0.1 port=1 connect_timeout=1', str(tmp_path / 'events.db'))
    clock = SimpleNamespace(ns=100_000_000_000)
    subscriptions = {}
    node = SimpleNamespace(
        create_publisher=lambda *a, **k: SimpleNamespace(publish=lambda m: None),
        create_subscription=lambda _, name, callback, qos: subscriptions.update({name: callback}),
        get_clock=lambda: SimpleNamespace(now=lambda: Time(nanoseconds=clock.ns)))
    panel = OperatorPanel(node, store, 'alice', real_b2=True, continuous=True, b2_root=tmp_path)
    sim = Live(panel, clock)
    sim.subscriptions = subscriptions
    yield sim
    panel.close()
    store.close()


def test_rotation_buttons_step_the_map_and_keep_the_toggle_in_sync(live):
    panel, plot = live.panel, live.panel.route_plot
    panel.rotate_left.click()
    panel.rotate_left.click()
    assert math.degrees(plot.view_angle()) == pytest.approx(30)
    panel.rotate_right.click()
    assert math.degrees(plot.view_angle()) == pytest.approx(15)
    panel.north_up.click()
    assert plot.view_angle() == 0

    plot.robot = (0.0, 0.0, math.radians(60))
    panel.heading_up.click()
    assert plot.rotation.heading_up and panel.heading_up.isChecked()
    assert math.degrees(plot.view_angle()) == pytest.approx(30)
    panel.rotate_left.click()     # leaves heading up, continuing from the angle on screen
    assert not plot.rotation.heading_up and not panel.heading_up.isChecked()
    assert math.degrees(plot.view_angle()) == pytest.approx(45)
    panel.heading_up.click()
    panel.north_up.click()
    assert not panel.heading_up.isChecked() and plot.view_angle() == 0


def test_the_chosen_rotation_survives_tab_changes(live):
    panel = live.panel
    panel.rotate_right.click()
    panel.views.setCurrentIndex(0)
    panel.views.setCurrentWidget(panel.route_page)
    assert math.degrees(panel.route_plot.view_angle()) == pytest.approx(-15)


def test_heading_up_tracks_the_odometry_heading_from_the_panel(live):
    panel, plot = live.panel, live.panel.route_plot
    live.tick(0.5)
    panel.heading_up.click()
    assert plot.view_angle() == pytest.approx(math.pi / 2)
    live.tick(3.0, wz=math.radians(20))      # turns 60 degrees to the left
    for _ in range(40):
        plot.advance_view(plot.rotation.stamp + 0.1)    # the panel does this at 10 Hz
    assert math.degrees(plot.rotation.heading) == pytest.approx(math.degrees(live.yaw), abs=0.4)
    assert math.degrees(plot.view_angle()) == pytest.approx(90 - math.degrees(live.yaw), abs=0.4)


def test_arena_heading_up_smooths_the_turn_after_an_idle_and_settles(live, monkeypatch):
    panel, plot = live.panel, live.panel.route_plot
    plot.live, plot.free_drive = False, True
    live.tick(0.1)
    panel.route_epoch = live.clock.ns
    panel.heading_up.click()
    clock = SimpleNamespace(monotonic=lambda: live.clock.ns * 1e-9)
    monkeypatch.setattr('rigsa_alpha.operator_panel.time', clock)
    # A long idle with unchanged transforms must keep the filter's clock current.
    live.clock.ns += 5_000_000_000
    panel.refresh_route_pose()
    live.clock.ns += 100_000_000
    stamp = Time(nanoseconds=live.clock.ns).to_msg()
    panel.tf_buffer.set_transform(make_tf(
        stamp, 'map', 'base_link', (0.0, 0.0, 0.0), yaw_quat(math.pi / 3)), 'test')
    panel.refresh_route_pose()
    assert 60 < math.degrees(plot.view_angle()) < 85
    for _ in range(30):
        live.clock.ns += 100_000_000
        panel.refresh_route_pose()
    assert math.degrees(plot.view_angle()) == pytest.approx(30, abs=0.4)


def test_lost_tf_freezes_view_preserving_velocity_state_until_pose_recovers(live):
    panel, plot = live.panel, live.panel.route_plot
    live.tick(0.6)
    panel.heading_up.click()
    angle = plot.view_angle()
    live.tick(0.8, vx=0.5, wz=1.5, pose=False)
    assert plot.robot is None and plot.view_angle() == angle
    assert plot.rotation.text() == 'Heading up · no B2 pose'
    assert live.texts()[0] in ('MOVING', 'ROTATING', 'PIVOTING')
    live.tick(0.05, vx=0.5)
    assert plot.rotation.text() == 'B2 heading up'
    assert plot.view_angle() == pytest.approx(math.pi / 2 - live.yaw)


def test_badge_avoids_a_person_pin_in_a_rotated_corner(plot, qapp):
    plot.show()
    plot.indicator.show()
    plot.rotate_view(5)
    qapp.processEvents()
    box = plot.indicator.geometry()
    x, y = plot.view_transform().world(box.center().x(), box.center().y())
    plot.events = ((7, 1, None, None, None, x, y),)
    plot.selected_event = 7
    image = plot.grab().toImage()
    assert drawn(image, at(plot, x, y), PINK)
    assert not plot.indicator.geometry().intersects(box)


def test_badge_fits_the_minimum_width_map(plot, qapp):
    plot.resize(plot.minimumWidth(), plot.minimumHeight())
    plot.show()
    plot.indicator.show()
    qapp.processEvents()
    assert plot.rect().contains(plot.indicator.geometry())


def test_indicator_is_a_non_blocking_overlay_in_the_map_corner(live):
    panel = live.panel
    plot = panel.route_plot
    indicator = plot.indicator
    panel.resize(1600, 1000)
    panel.show()
    QApplication.processEvents()
    assert not indicator.isHidden()
    assert indicator.testAttribute(Qt.WA_TransparentForMouseEvents)
    assert all(child.testAttribute(Qt.WA_TransparentForMouseEvents)
               for child in indicator.findChildren(QWidget))
    box = indicator.geometry()
    assert box.left() >= MARGIN_X and box.bottom() <= plot.height() - MARGIN_Y
    assert box.top() > plot.height() / 2     # clear of the compass in the top left


def test_the_simulation_map_has_no_motion_indicator(qapp, tmp_path):
    store = EventStore('host=127.0.0.1 port=1 connect_timeout=1', str(tmp_path / 'e.db'))
    node = SimpleNamespace(create_publisher=lambda *a, **k: SimpleNamespace(publish=print),
                           create_subscription=lambda *a, **k: None)
    panel = OperatorPanel(node, store, 'alice')
    try:
        assert panel.route_plot.indicator.isHidden()
    finally:
        panel.close()
        store.close()


def test_indicator_says_motion_unknown_without_any_motion_data(live):
    live.panel.refresh_live_view()
    assert live.texts() == ('Motion unknown', '', '', 'No B2 velocity or odometry')
    assert live.indicator.title.styleSheet() == 'color: #8a96a3'
    live.tick(2.0, vx=0.5)
    assert live.texts()[0] == 'MOVING'
    live.clock.ns += 2_000_000_000     # the feeds stop
    live.panel.refresh_live_view()
    assert live.texts()[0] == 'Motion unknown'


def test_indicator_ignores_a_velocity_that_is_not_in_the_map_frame(live):
    msg = TwistStamped()
    msg.header.frame_id = 'odom'
    msg.header.stamp = Time(nanoseconds=live.clock.ns).to_msg()
    msg.twist.linear.x = 1.0
    live.panel.on_base_velocity(msg)
    live.panel.refresh_live_view()
    assert live.texts()[0] == 'Motion unknown'


def test_indicator_shows_each_state_with_speed_turn_direction_and_detection_hint(live):
    live.tick(2.0)
    assert live.texts() == ('PARKED', '0.00 m/s · 0 °/s', 'stationary', HINT_PARKED)
    assert live.indicator.title.styleSheet() == 'color: #4cb782'

    live.tick(2.0, vx=0.62)
    assert live.texts() == ('MOVING', '0.62 m/s · 0 °/s', 'forward', HINT_MOVING)
    assert live.indicator.title.styleSheet() == 'color: #4aa3ff'

    live.tick(2.0, wz=math.radians(30))
    title, speed, direction, hint = live.texts()
    assert (title, direction, hint) == ('ROTATING', 'turning left', HINT_MOVING)
    assert speed == '0.00 m/s · 30 °/s left'

    for _ in range(60):      # walking an arc: the map-frame velocity turns with the heading
        live.tick(0.05, vx=0.5 * math.cos(live.yaw), vy=0.5 * math.sin(live.yaw),
                  wz=-math.radians(20))
    title, speed, direction, hint = live.texts()
    assert (title, direction, hint) == ('PIVOTING', 'forward · turning right', HINT_MOVING)
    assert speed.endswith('20 °/s right')


def test_indicator_direction_is_relative_to_the_b2_not_the_map(live):
    live.yaw = math.pi / 2
    live.tick(1.0, vx=0.5)       # facing +y, moving along +x: to the B2's right
    assert live.texts()[2] == 'right'
    live.tick(1.0, vy=-0.3)      # moving along -y: backward
    assert live.texts()[2] == 'backward'


def test_indicator_changes_state_with_hysteresis_not_flicker(live):
    live.tick(2.0)
    states = []
    for speed in (0.5, 0.5, 0.2, 0.08, 0.5, 0.0, 0.0):
        live.tick(0.3, vx=speed)
        states.append(live.texts()[0])
    assert states[:5] == ['MOVING'] * 5
    assert states[5] == 'MOVING' and live.texts()[2] == 'stopping'
    live.tick(1.5)
    assert live.texts()[0] == 'PARKED'


def test_parked_hint_depends_on_the_confirmed_clutter_removal_mode(live):
    live.tick(2.0)
    assert live.texts()[3] == HINT_PARKED
    live.cloud(1.0)
    live.tick(0.1)
    assert live.texts()[3] == HINT_STANDING
    live.cloud(0.5)      # unconfirmed counts as off
    live.tick(0.1)
    assert live.texts()[3] == HINT_PARKED
    live.cloud(0.0)
    live.tick(0.1)
    assert live.texts()[3] == HINT_PARKED
    live.cloud(1.0)
    live.tick(1.5)       # the tag is older than a second
    assert live.texts()[3] == HINT_PARKED


def test_moving_hint_does_not_depend_on_the_clutter_removal_tag(live):
    live.tick(0.5, vx=0.5)
    live.cloud(1.0)
    live.tick(1.5, vx=0.5)
    assert live.texts()[0] == 'MOVING' and live.texts()[3] == HINT_MOVING


def test_an_empty_cloud_keeps_the_last_tag(live):
    live.tick(2.0)
    live.cloud(1.0)
    stamp = Time(nanoseconds=live.clock.ns).to_msg()
    live.panel.on_radar(make_cloud([], stamp, fields=(*CLOUD_FIELDS, 'clutter_removal')))
    live.tick(0.1)
    assert live.texts()[3] == HINT_STANDING


def test_indicator_falls_back_to_odometry_when_there_is_no_velocity_feed(live):
    live.tick(3.0, velocity=False)
    assert live.texts()[0] == 'PARKED'
    live.tick(3.0, vx=0.4, velocity=False)
    assert live.texts()[0] == 'MOVING'
    assert live.panel.motion.source == 'odometry'
    live.tick(3.0, wz=math.radians(25), velocity=False)
    assert live.texts()[0] == 'ROTATING'


def test_the_velocity_feed_is_not_touched_by_the_ui_and_the_ui_only_changes_on_change(live):
    live.tick(2.0)
    indicator = live.indicator
    shown = []
    original = indicator.show_motion
    indicator.show_motion = lambda view: (shown.append(view), original(view))[1]
    texts = []
    original_set = indicator.title.setText
    indicator.title.setText = lambda text: (texts.append(text), original_set(text))[1]
    msg = TwistStamped()
    msg.header.frame_id = 'map'
    for i in range(500):
        msg.header.stamp = Time(nanoseconds=live.clock.ns + i).to_msg()
        live.panel.on_base_velocity(msg)
    assert shown == []      # the subscription callback only stores the sample
    for _ in range(20):
        live.panel.refresh_live_view()
    assert len(shown) == 20 and texts == []
    assert len(live.panel.motion.poses) < 20


def _preview_image(widget):
    # The mesh is rendered on a worker; wait for its result before comparing pixels.
    spy = QSignalSpy(widget._mesh_result.ready)
    first = widget.grab().toImage()
    if not widget._mesh_pending:
        return first
    while widget._mesh_pending:
        seen = len(spy)
        QApplication.processEvents()
        if widget._mesh_pending and len(spy) == seen:
            assert spy.wait(1000)
    return widget.grab().toImage()


def test_b2_load_threshold_tints_the_rendered_feet(qapp):
    widget = RobotView(None)
    sample = Sample(.5, 0., 0., .52, forces=(20, 19, 19, 20))
    widget.set_frame(Frame(sample, sample.yaw, 0., 0., 0., 'PARKED', False))
    image = _preview_image(widget)
    colors = [pixel(image, QPointF(x, y)) for y in range(80, 127) for x in range(45, 165)]
    assert any(g > r + 20 and g > b + 20 for r, g, b in colors)
    assert any(r > g + 15 and g > b + 20 for r, g, b in colors)
    widget.close()


def _body_highlight(image):
    return max(min(pixel(image, QPointF(x, y))) for x in range(72, 136) for y in range(45, 78))


def test_preview_keeps_mesh_on_first_show_and_through_view_changes(live, monkeypatch):
    panel, plot = live.panel, live.panel.route_plot
    view = plot.robot_view
    monkeypatch.setattr('rigsa_alpha.robot_view.time',
                        SimpleNamespace(monotonic_ns=lambda: live.clock.ns))
    # Do not let a worker finish. Each grab must show a robot immediately, even when
    # a real render would still be waiting on the event loop or on the thread pool.
    view._mesh_start.timeout.disconnect()
    live.yaw = .55
    live.tick(.1)
    panel.show()

    def visible_mesh():
        live.clock.ns += 100_000_000
        plot.grab()
        assert view.isVisible()
        assert _body_highlight(view.grab().toImage()) > 120

    visible_mesh()
    panel.heading_up.click()
    visible_mesh()
    panel.robot_view_toggle.click()
    panel.robot_view_toggle.click()
    panel.resize(panel.width() + 120, panel.height() + 40)
    visible_mesh()
    monkeypatch.setattr(view, 'devicePixelRatioF', lambda: 2.)
    visible_mesh()


@pytest.mark.parametrize('live', [True], indirect=True)
def test_recorded_health_and_body_telemetry_stales_even_if_tf_is_live(live, qapp, monkeypatch):
    # crowd_walking_raw +184.895 s: the relay's raw recording has real tilt and velocity,
    # but no populated foot fields. A fresh packet must not be discarded with those fields.
    packet = SimpleNamespace(
        imu_state=SimpleNamespace(rpy=(.0184026, .0225165, .558175)),
        body_height=.5302827, mode=18, gait_type=1, foot_position_body=(0.,) * 12,
        foot_force=(0,) * 4, velocity=(-.3662523, -.0812342, .0341775), yaw_speed=-.0788296)
    monkeypatch.setattr('rigsa_alpha.robot_view.time',
                        SimpleNamespace(monotonic_ns=lambda: live.clock.ns))
    panel, plot = live.panel, live.panel.route_plot
    panel.show()
    live.yaw = packet.imu_state.rpy[2]
    live.tick(.1)
    live.subscriptions[STATE_TOPIC](packet)
    panel.refresh_live_view()
    qapp.processEvents()
    view = plot.robot_view
    assert (view.frame.sample.roll, view.frame.sample.pitch) == pytest.approx(
        packet.imu_state.rpy[:2])
    assert view.frame.sample.height == pytest.approx(packet.body_height)
    assert view.frame.sample.q is None and not view.frame.sample.forces
    assert not view.frame.stale
    fresh = _body_highlight(_preview_image(view))
    assert fresh > 120                     # the actual shell painted over the dark card
    live.tick(1.0)
    assert not view.frame.stale
    live.tick(.1)
    assert plot.robot is not None and view.frame.stale
    stale = _preview_image(view)
    assert 60 < _body_highlight(stale) < fresh - 10


@pytest.mark.parametrize('live', [False], indirect=True)
def test_no_unitree_messages_still_shows_tf_tilt_and_velocity_without_animating_legs(live):
    panel = live.panel
    assert not panel.recording.state_subscribed and STATE_TOPIC not in live.subscriptions
    live.tick(.2, vx=.35, vy=.24, wz=.4)
    stamp = Time(nanoseconds=live.clock.ns + 1).to_msg()
    r = .22
    panel.tf_buffer.set_transform(make_tf(
        stamp, 'map', 'base_link', (live.x, live.y, 0), (math.sin(r / 2), 0, 0, math.cos(r / 2))),
        'test')
    live.clock.ns += 1
    panel.refresh_live_view()
    frame = panel.route_plot.robot_view.frame
    assert (frame.vx, frame.vy, frame.turn) == pytest.approx((.35, .24, .4))
    assert frame.sample.roll == pytest.approx(r)
    assert frame.sample.height is None and frame.sample.q is None
    assert not frame.stale


def test_preview_nose_follows_manual_and_heading_up_rotations(live, qapp, monkeypatch):
    panel, plot = live.panel, live.panel.route_plot
    monkeypatch.setattr('rigsa_alpha.robot_view.time',
                        SimpleNamespace(monotonic_ns=lambda: live.clock.ns))
    panel.show()
    live.yaw = math.radians(30)
    live.tick(.1)

    def lidar_pixels(image, yaw):
        # The lidar is the raised dark assembly at +.34218 m along the MJCF body's nose.
        x = WIDTH / 2 + SCALE * .34218 * math.cos(yaw)
        y = 94 - SCALE * (COS_EL * (STANDING_HEIGHT + .20) + SIN_EL * .34218 * math.sin(yaw))
        return sum(8 < r == g == b < 56 for r, g, b in (
            pixel(image, QPointF(round(x) + i, round(y) + j))
            for i in range(-4, 5) for j in range(-3, 4)))

    for button in (None, panel.rotate_left, panel.heading_up, panel.rotate_right, panel.north_up):
        if button is not None:
            button.click()
        live.clock.ns += 100_000_000
        qapp.processEvents()
        image = _preview_image(plot.robot_view)
        view = plot.view_transform()
        anchor = view.point(0, 0)
        arrow = view.point(math.cos(live.yaw), math.sin(live.yaw)) - anchor
        heading = math.atan2(-arrow.y(), arrow.x())
        front, back = lidar_pixels(image, heading), lidar_pixels(image, heading + math.pi)
        assert front >= 8 and front > back


def test_preview_clears_the_badge_compass_controls_and_person_marker(live, qapp):
    panel, plot = live.panel, live.panel.route_plot
    panel.show()
    panel.heading_up.click()
    qapp.processEvents()
    view = plot.robot_view
    assert view.isVisible() and view.testAttribute(Qt.WA_TransparentForMouseEvents)
    box = view.geometry()
    assert not box.intersects(plot.indicator.geometry())
    assert box.left() > MARGIN_X + 160  # compass and its heading-up label are on the left
    assert panel.route_page.mapFromGlobal(view.mapToGlobal(view.rect().bottomRight())).y() < (
        panel.drive_tools.y())
    x, y = plot.view_transform().world(box.center().x(), box.center().y())
    plot.events = ((7, 1, None, None, None, x, y),)
    plot.selected_event = 7
    image = plot.grab().toImage()
    assert drawn(image, at(plot, x, y), PINK)
    assert not view.isVisible() or not view.geometry().contains(box.center())
    panel.robot_view_toggle.click()
    assert not view.isVisible()
    plot.events = ()
    panel.robot_view_toggle.click()
    qapp.processEvents()
    assert view.isVisible()


def test_preview_stays_visible_when_a_track_label_reaches_into_the_top_right_corner(live, qapp):
    panel, plot = live.panel, live.panel.route_plot
    live.tick(.1)
    panel.heading_up.click()
    panel.show()
    qapp.processEvents()
    view = plot.robot_view
    assert view.isVisible()
    first = view.geometry()
    x, y = plot.view_transform().world(first.left() - 24, first.center().y())
    plot.events = ((7, 123, None, None, None, x, y),)
    plot.selected_event = 7
    plot.grab()
    assert view.isVisible() and view.geometry().top() > first.top()
    assert not view.geometry().intersects(plot.indicator.geometry())


# ------------------------------------------------------------------------------ ghost trails

GHOST_RGB = (90, 169, 255)      # TRACK_COLORS[0]


def ghost_with_break():
    points = [(-3.0, 3.0, 0.0), (-1.0, 3.0, 1.0), None, (5.0, 3.0, 2.0), (7.0, 3.0, 3.0)]
    return GhostTrail(1, 'P1 · #1 · 12:00:00', '#5aa9ff', points, (-1.0, 3.0))


def test_a_ghost_trail_is_dashed_breaks_at_a_jump_and_marks_start_end_and_alert(plot):
    # Arrange
    plot.set_ghost(ghost_with_break())
    image = plot.grab().toImage()
    row = [pixel(image, at(plot, -3.0 + 0.05 * k, 3.0)) for k in range(21)]
    # Assert: the line is there but dashed, so some pixels along it are still background
    assert any(close(c, GHOST_RGB, 70) for c in row)
    assert any(close(c, BACKGROUND, 12) for c in row)
    # the break: nothing is drawn between the two runs
    gap = [pixel(image, at(plot, x, 3.0)) for x in (1.5, 2.0, 2.5, 3.0)]
    assert all(close(c, BACKGROUND, 12) for c in gap)
    # start ring, end square and the alert diamond (pink) are drawn
    assert drawn(image, at(plot, -3.0, 3.0) + QPointF(5, 0), GHOST_RGB, 70)    # the ring
    assert drawn(image, at(plot, 7.0, 3.0), GHOST_RGB, 40)
    assert drawn(image, at(plot, -1.0, 3.0), PINK, 40)


@pytest.mark.parametrize('turns', [3, -5, 12])
def test_the_ghost_trail_lands_on_the_map_whatever_the_rotation_and_after_panning(plot, turns):
    # Arrange
    plot.rotate_view(turns)
    plot.set_ghost(ghost_with_break())
    plot.grab()
    # Act: pan (the cached picture is moved, not redrawn)
    plot.center = (2.5, 3.5)
    image = plot.grab().toImage()
    # Assert: dashes lie along the first run, still in line with the end marker
    span = [pixel(image, at(plot, -3.0 + 0.05 * k, 3.0)) for k in range(41)]
    assert any(close(c, GHOST_RGB, 70) for c in span)
    assert drawn(image, at(plot, 7.0, 3.0), GHOST_RGB, 40)


def test_no_ghost_is_drawn_after_it_is_cleared(plot):
    plot.set_ghost(ghost_with_break())
    plot.set_ghost(None)
    image = plot.grab().toImage()
    assert close(pixel(image, at(plot, 6.0, 3.0)), BACKGROUND, 12)
    assert plot.ghost is None


def test_a_ghost_on_screen_leaves_the_view_alone_and_one_off_screen_is_brought_in(plot):
    # Arrange: the view is at (2, 3), zoom 2, following nobody
    # Act: a trail near the centre
    plot.set_ghost(ghost_with_break())
    # Assert
    assert (plot.center, plot.zoom, plot.follow) == ((2.0, 3.0), 2.0, False)
    # Act: a trail far away, bigger than the screen
    far = GhostTrail(2, 'P2', '#5fd37f', [(40.0, 30.0, 0.0), (80.0, 60.0, 9.0)], (40.0, 30.0))
    plot.set_ghost(far)
    # Assert: centred on it, zoomed out to show all of it, no longer following the B2
    view = plot.view_transform()
    assert plot.center == pytest.approx((60.0, 45.0)) and not plot.follow
    for x, y in ((40.0, 30.0), (80.0, 60.0)):
        assert view.rect.contains(view.point(x, y))


def test_a_ghost_on_screen_does_not_stop_the_map_following_the_b2(plot):
    plot.follow = True
    plot.robot = (2.0, 3.0, 0.0)
    plot.set_ghost(ghost_with_break())
    assert plot.follow


def test_a_rotated_map_still_brings_a_far_ghost_into_view(plot):
    plot.rotate_view(5)
    far = GhostTrail(2, 'P2', '#5fd37f', [(-50.0, 20.0, 0.0), (-30.0, -20.0, 9.0)], None)
    plot.set_ghost(far)
    view = plot.view_transform()
    assert all(view.rect.contains(view.point(x, y)) for x, y in ((-50.0, 20.0), (-30.0, -20.0)))


def test_escape_on_the_map_asks_to_clear_only_while_a_ghost_is_shown(plot):
    spy = QSignalSpy(plot.clear_requested)
    QTest.keyClick(plot, Qt.Key_Escape)
    assert len(spy) == 0
    plot.set_ghost(ghost_with_break())
    QTest.keyClick(plot, Qt.Key_Escape)
    assert len(spy) == 1


def test_drawing_a_2000_point_ghost_trail_takes_under_two_milliseconds(plot):
    # Arrange: a wandering 2000-point trail across the view, with the view rotated
    points = [(2.0 + 3.0 * math.sin(k / 150.0), 3.0 + 2.0 * math.cos(k / 90.0), float(k))
              for k in range(2000)]
    plot.set_ghost(GhostTrail(1, 'P1', '#5aa9ff', points, points[0][:2]))
    plot.rotate_view(3)
    image = QImage(800, 600, QImage.Format_ARGB32_Premultiplied)
    view = plot.view_transform()
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    try:
        plot.draw_ghost(painter, view, [], None)           # the first frame draws the picture
        best = math.inf
        for _ in range(5):                                  # best of five: a busy machine only
            start = time.perf_counter()                     # slows a batch, never speeds it up
            for _ in range(10):
                plot.draw_ghost(painter, view, [], None)
            best = min(best, (time.perf_counter() - start) / 10)
    finally:
        painter.end()
    assert best < 0.002
