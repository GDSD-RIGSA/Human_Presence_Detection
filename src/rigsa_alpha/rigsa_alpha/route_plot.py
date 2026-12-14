"""Top-down waypoint or live odometry view."""
import math
from functools import lru_cache

from python_qt_binding.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from python_qt_binding.QtGui import (QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF,
                                     QTransform)
from python_qt_binding.QtWidgets import QWidget

from rigsa_alpha.motion_indicator import MotionIndicator
from rigsa_alpha.obstacle_grid import CELL_M
from rigsa_alpha.scenario import ARENA_X, ARENA_Y
from rigsa_alpha.track_paths import FADE_S

PLAN_COLOR = '#8192ab'
PATH_COLOR = '#66dbed'
SCAN_COLOR = '#ffc76b'
PERSON_COLOR = '#f4a1d7'
OBSTACLE_FILL = QColor(220, 112, 38, 90)    # translucent so returns and pins show through
OBSTACLE_EDGE = QPen(QColor(220, 112, 38, 200), 1)
OBSTACLE_EDGE.setCosmetic(True)
LABEL_BG = QColor(17, 29, 42, 215)
# One colour per person (by alert number) for live tracks and their paths; none of them is the
# orange of obstacles, the gold of radar returns, the cyan odometry trail or the pink alert pins.
TRACK_COLORS = ('#5aa9ff', '#5fd37f', '#b48cff', '#c6e85a', '#ff6b6b')
FALSE_ALARM_COLOR = '#8a96a3'
TRACK_STATE_TEXT = {'new': '', 'ack': ' · ACK', 'false_alarm': ' · FALSE ALARM'}
GHOST_ALPHA = 0.6
GHOST_MARGIN_PX = 6            # room around the cached picture of a ghost trail for the pen
GHOST_MAX_PIXELS = 4_000_000   # a larger picture is not cached (a huge trail, zoomed in)
# Label ranks: 0 always drawn; higher ranks are placed in order and skipped where they would
# overlap a label already placed.
KEEP, TRACK, OTHER = 0, 1, 2
DRIVE_KEYS = {Qt.Key_W, Qt.Key_A, Qt.Key_S, Qt.Key_D,
              Qt.Key_Up, Qt.Key_Left, Qt.Key_Down, Qt.Key_Right}
ROTATE_STEP = math.radians(15)
HEADING_DEADBAND = math.radians(2)    # heading changes smaller than this do not turn the view
HEADING_SETTLE = math.radians(0.3)    # a turning view stops this close to the heading
HEADING_TAU_S = 0.3                   # low-pass time constant of the heading-up view
UPRIGHT = math.radians(0.5)           # tick labels line up with the axes within this angle
MARGIN_X, MARGIN_Y = 28, 30           # grid area inset from the widget edge


class ViewRotation:
    """
    How the map is turned on screen.

    angle is the counter-clockwise rotation of the world; north up is 0. Heading up turns the view
    so the B2 faces up, following a low-passed heading that ignores jitter under two degrees.
    Otherwise the view is at the manual angle.
    """

    def __init__(self):
        self.heading_up = False
        self.manual = 0.0
        self.heading = None     # filtered B2 heading while heading up
        self.pose_known = False
        self.tracking = False   # the filtered heading is catching up with the B2
        self.stamp = 0.0

    @property
    def angle(self):
        if self.heading_up and self.heading is not None:
            return math.remainder(math.pi / 2 - self.heading, math.tau)
        return self.manual

    def set_heading_up(self, on, yaw=None):
        self.heading_up = on
        self.heading = yaw if on else None
        self.pose_known = on and yaw is not None
        self.tracking = False

    def step(self, turns):
        """Rotate by turns x 15 degrees (counter-clockwise positive), ending heading-up mode."""
        self.manual = math.remainder(self.angle + turns * ROTATE_STEP, math.tau)
        self.set_heading_up(False)

    def reset(self):
        self.manual = 0.0
        self.set_heading_up(False)

    def track(self, yaw, now):
        """Follow the B2 heading (radians, None if unknown) at monotonic time now (seconds)."""
        dt = min(max(now - self.stamp, 0.0), 1.0)
        self.stamp = now
        if not self.heading_up:
            return
        if yaw is None:
            self.pose_known = self.tracking = False
            return  # keep the map oriented where it was, but do not claim a live heading
        if not self.pose_known:
            self.heading = yaw
            self.pose_known = True
            return
        error = math.remainder(yaw - self.heading, math.tau)
        if not self.tracking and abs(error) < HEADING_DEADBAND:
            return
        if abs(error) < HEADING_SETTLE:
            self.heading, self.tracking = yaw, False
            return
        self.tracking = True
        self.heading = math.remainder(
            self.heading + error * (1 - math.exp(-dt / HEADING_TAU_S)), math.tau)

    def text(self):
        angle = math.degrees(self.angle)
        if self.heading_up:
            return 'B2 heading up' if self.pose_known else 'Heading up · no B2 pose'
        if abs(angle) < 0.5:
            return 'North up'
        return f'Rotated {abs(angle):.0f}° {"ccw" if angle > 0 else "cw"}'


class ViewTransform:
    """World metres to widget pixels: rotate by angle about ref, scale, flip y, move to origin."""

    def __init__(self, ref, origin, scale, angle, rect):
        self.ref, self.origin, self.scale, self.angle, self.rect = ref, origin, scale, angle, rect
        self.cos, self.sin = math.cos(angle), math.sin(angle)

    def point(self, x, y):
        dx, dy = x - self.ref[0], y - self.ref[1]
        return QPointF(self.origin[0] + self.scale * (self.cos * dx - self.sin * dy),
                       self.origin[1] - self.scale * (self.sin * dx + self.cos * dy))

    def world(self, px, py):
        u, v = (px - self.origin[0]) / self.scale, (self.origin[1] - py) / self.scale
        return (self.ref[0] + self.cos * u + self.sin * v,
                self.ref[1] - self.sin * u + self.cos * v)

    def world_bounds(self):
        """Axis-aligned world box covering the grid area, whatever the rotation."""
        corners = [self.world(x, y) for x in (self.rect.left(), self.rect.right())
                   for y in (self.rect.top(), self.rect.bottom())]
        xs, ys = zip(*corners)
        return min(xs), max(xs), min(ys), max(ys)


def person_color(event, state):
    """Colour of a person's dot, path and ghost trail."""
    return FALSE_ALARM_COLOR if state == 'false_alarm' else TRACK_COLORS[(event - 1) % 5]


class GhostTrail:
    """
    The stored path of one alerted person, kept on the map after the live track is gone.

    points: (x, y, t) and None where the track jumped (the line breaks there). The path is built
    once, in world metres, and drawn once per zoom and rotation into a picture that panning only
    moves, so a frame costs the same however many points the trail has.
    """

    def __init__(self, event, label, color, points, alert_xy):
        self.event, self.label, self.color, self.alert_xy = event, label, color, alert_xy
        self.path = QPainterPath()
        for run in path_segments(points):
            self.path.moveTo(run[0][0], run[0][1])
            for point in run[1:]:
                self.path.lineTo(point[0], point[1])
        real = [p[:2] for p in points if p is not None]
        self.start = real[0] if real else None
        self.end = real[-1] if real else None
        xy = real + ([tuple(alert_xy)] if alert_xy is not None else [])
        self.bounds = ((min(x for x, _ in xy), max(x for x, _ in xy),
                        min(y for _, y in xy), max(y for _, y in xy)) if xy else None)
        self.picture = None      # (zoom and rotation key, QImage or None, its screen offset)

    def pen(self):
        color = QColor(self.color)
        color.setAlphaF(GHOST_ALPHA)
        pen = QPen(color, 2.5, Qt.DashLine, Qt.RoundCap, Qt.RoundJoin)
        pen.setCosmetic(True)
        return pen

    def render(self, scale, cos, sin):
        """
        The dashed line drawn at this zoom and rotation: (QImage, (x, y) of its corner relative
        to where the world origin lands on screen), or None when it would be too large.
        """
        key = (round(scale, 4), round(cos, 6), round(sin, 6))
        if self.picture is not None and self.picture[0] == key:
            return self.picture[1:] if self.picture[1] is not None else None
        c, s = cos * scale, sin * scale
        xmin, xmax, ymin, ymax = self.bounds
        corners = [(c * x - s * y, -s * x - c * y) for x in (xmin, xmax) for y in (ymin, ymax)]
        left, top = min(x for x, _ in corners), min(y for _, y in corners)
        width = math.ceil(max(x for x, _ in corners) - left) + 2 * GHOST_MARGIN_PX
        height = math.ceil(max(y for _, y in corners) - top) + 2 * GHOST_MARGIN_PX
        offset = (left - GHOST_MARGIN_PX, top - GHOST_MARGIN_PX)
        if width * height > GHOST_MAX_PIXELS:
            self.picture = key, None, None
            return None
        image = QImage(width, height, QImage.Format_ARGB32_Premultiplied)
        image.fill(Qt.transparent)
        p = QPainter(image)
        try:
            p.setRenderHint(QPainter.Antialiasing)
            p.setWorldTransform(QTransform(c, -s, -s, -c, -offset[0], -offset[1]))
            p.setPen(self.pen())
            p.drawPath(self.path)
        finally:
            p.end()
        self.picture = key, image, offset
        return image, offset


class RoutePlot(QWidget):
    view_changed = Signal()
    clear_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(310, 300)
        self.plan = ()
        self.observed = []
        self.scans = ()
        self.robot = None
        self.events = ()
        self.selected_event = None
        self.live = False
        self.returns = ()
        self.obstacles = ()
        self.tracks = ()   # (track id, event, state, distance, path, age) from TrackPaths
        self.ghost = None  # GhostTrail of the selected event
        self.free_drive = False
        self.follow = True
        self.center = (0.0, 0.0)
        self.zoom = 2.0
        self.drag = None
        self.keys = set()
        self.rotation = ViewRotation()
        self.indicator = MotionIndicator(self)
        self.indicator_corner = 0
        self.indicator.resized.connect(self.update)
        self.indicator.hide()
        self.robot_view = None
        self.show_robot_view = False
        self.robot_view_corner = 0
        self.setFocusPolicy(Qt.StrongFocus)

    def resizeEvent(self, event):  # noqa: N802 - Qt override
        super().resizeEvent(event)
        self.indicator.fit_width(self.width() - 12)

    def _place_indicator(self, markers, compass):
        width, height = self.indicator.width(), self.indicator.height()
        left = min(MARGIN_X + 6, (self.width() - width) // 2)
        right = self.width() - left - width
        bottom, top = self.height() - MARGIN_Y - height - 6, MARGIN_Y + 6
        corners = ((left, bottom), (right, bottom), (left, top), (right, top))
        # Keep the current corner on ties, including after a resize. Measure on screen, after
        # rotation, pan and zoom; leave room for the compass and its heading label.
        best, best_score = 0, len(markers) + 1
        for corner, (x, y) in enumerate(corners):
            if compass and (corner == 2 or (corner == 3 and x < MARGIN_X + 210)):
                continue
            score = sum(x - 58 <= marker.x() <= x + width + 10
                        and y - 16 <= marker.y() <= y + height + 10 for marker in markers)
            if score < best_score or (score == best_score and corner == self.indicator_corner):
                best, best_score = corner, score
        self.indicator_corner = best
        x, y = corners[best]
        if x != self.indicator.x() or y != self.indicator.y():
            self.indicator.move(x, y)

    def set_robot_view_visible(self, visible):
        self.show_robot_view = visible
        if not visible:
            self.robot_view.hide()
        self.update()

    def _place_robot_view(self, markers, labels, compass_box, angle):
        view = self.robot_view
        width, height = view.width(), view.height()
        left, top = MARGIN_X + 6, MARGIN_Y + 6
        right_inset = 7
        # A turned map has no bottom tick numbers to reserve room for.
        bottom_inset = top if abs(angle) <= UPRIGHT else 10
        right = self.width() - right_inset - width
        bottom = self.height() - bottom_inset - height
        corners = ((right, top), (right, bottom), (left, top), (left, bottom))
        area = QRectF(self.rect()).adjusted(left, top, -right_inset, -bottom_inset)
        labels.append(compass_box)
        if not self.indicator.isHidden():
            labels.append(QRectF(self.indicator.geometry()).adjusted(-6, -6, 6, 6))
        # Prefer the same corner to avoid jumping during pan/zoom. If all are occupied, give
        # the map priority; the preview returns by itself as soon as a corner clears.
        for corner in dict.fromkeys((self.robot_view_corner, 0, 1, 2, 3)):
            x, y = corners[corner]
            box = QRectF(x, y, width, height)
            if not area.contains(box) or any(box.intersects(r) for r in labels):
                continue
            near = box.adjusted(-14, -14, 14, 14)
            if any(near.contains(mark) for mark in markers):
                continue
            self.robot_view_corner = corner
            if x != view.x() or y != view.y():
                view.move(x, y)
            view.set_map_angle(angle)
            view.show()
            return
        view.hide()

    def view_angle(self):
        """Rotation of the world on screen; only the live and arena maps can be turned."""
        return self.rotation.angle if self.free_drive or self.live else 0.0

    def rotate_view(self, turns):
        self.rotation.step(turns)
        self.view_changed.emit()
        self.update()

    def reset_north(self):
        self.rotation.reset()
        self.view_changed.emit()
        self.update()

    def set_heading_up(self, on):
        self.rotation.set_heading_up(on, None if self.robot is None else self.robot[2])
        self.view_changed.emit()
        self.update()

    def advance_view(self, now):
        """Follow the B2 pose; now is monotonic seconds."""
        if self.follow and self.robot is not None:
            self.center = self.robot[:2]
        self.rotation.track(None if self.robot is None else self.robot[2], now)

    def drive_axes(self):
        keys = self.keys
        return (int(bool(keys & {Qt.Key_W, Qt.Key_Up}))
                - int(bool(keys & {Qt.Key_S, Qt.Key_Down})),
                int(bool(keys & {Qt.Key_A, Qt.Key_Left}))
                - int(bool(keys & {Qt.Key_D, Qt.Key_Right})))

    def set_ghost(self, ghost):
        """Show the ghost trail of the selected event (None clears it)."""
        self.ghost = ghost
        if ghost is not None and ghost.bounds is not None:
            self.reveal(*ghost.bounds)
        self.update()

    def reveal(self, xmin, xmax, ymin, ymax):
        """Pan and zoom out until the box is on the map; one already on it moves nothing."""
        if not (self.free_drive or self.live):
            return
        view = self.view_transform()
        corners = [view.point(x, y) for x in (xmin, xmax) for y in (ymin, ymax)]
        if all(view.rect.contains(c) for c in corners):
            return
        self.follow = False
        self.center = ((xmin + xmax) / 2, (ymin + ymax) / 2)
        view = self.view_transform()
        corners = [view.point(x, y) for x in (xmin, xmax) for y in (ymin, ymax)]
        wide = max(abs(c.x() - view.origin[0]) for c in corners) or 1.0
        high = max(abs(c.y() - view.origin[1]) for c in corners) or 1.0
        fit = min(1.0, 0.9 * view.rect.width() / 2 / wide, 0.9 * view.rect.height() / 2 / high)
        self.zoom = max(0.75, self.zoom * fit)

    def keyPressEvent(self, event):  # noqa: N802 - Qt override
        if event.key() == Qt.Key_Escape and self.ghost is not None:
            self.clear_requested.emit()
            return
        if self.free_drive and event.key() in DRIVE_KEYS:
            if not event.isAutoRepeat():
                self.keys.add(event.key())
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):  # noqa: N802 - Qt override
        if self.free_drive and event.key() in DRIVE_KEYS:
            if not event.isAutoRepeat():
                self.keys.discard(event.key())
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event):  # noqa: N802 - Qt override
        self.keys.clear()
        super().focusOutEvent(event)

    def recenter(self):
        self.follow = True
        self.zoom = 2.0
        self.setFocus()
        self.update()

    def overview(self):
        self.follow = False
        self.center = (0.0, 0.0)
        self.zoom = 1.0
        self.update()

    def wheelEvent(self, event):  # noqa: N802 - Qt override
        if not (self.free_drive or self.live):
            return super().wheelEvent(event)
        self.zoom = max(0.75, min(8.0, self.zoom * 1.2 ** (event.angleDelta().y() / 120)))
        self.update()

    def mousePressEvent(self, event):  # noqa: N802 - Qt override
        if (self.free_drive or self.live) and event.button() == Qt.LeftButton:
            self.setFocus()
            self.drag = event.pos()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):  # noqa: N802 - Qt override
        if self.drag is not None and event.buttons() & Qt.LeftButton:
            delta = event.pos() - self.drag
            if delta.x() or delta.y():
                self.drag = event.pos()
                x, y = self.pan_target(delta.x(), delta.y())
                self.follow = False
                self.center = ((x, y) if self.live else
                               (max(-ARENA_X, min(ARENA_X, x)),
                                max(-ARENA_Y, min(ARENA_Y, y))))
                self.update()
        else:
            super().mouseMoveEvent(event)

    def pan_target(self, dx, dy):
        """View centre after the map is dragged dx, dy pixels; drags follow the screen."""
        view = self.view_transform()
        return view.world(self.width() / 2 - dx, self.height() / 2 - dy)

    def mouseReleaseEvent(self, event):  # noqa: N802 - Qt override
        self.drag = None
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event):  # noqa: N802 - Qt override
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.Antialiasing)
            p.fillRect(self.rect(), QColor('#111d2a'))
            if self.plan or self.live:
                self.draw_map(p)
            else:
                p.setPen(QColor('#c1d3e4'))
                p.drawText(self.rect(), Qt.AlignCenter, 'No waypoint route published')
        finally:
            p.end()

    def view_transform(self):
        w, h = self.width(), self.height()
        if self.free_drive or self.live:
            scale = min((w - 2 * MARGIN_X) / (2 * ARENA_X),
                        (h - 2 * MARGIN_Y) / (2 * ARENA_Y)) * self.zoom
            rect = QRectF(MARGIN_X, MARGIN_Y, w - 2 * MARGIN_X, h - 2 * MARGIN_Y)
            # The view centre is the middle of the widget, so rotation turns the map about it.
            ref = self.robot[:2] if self.follow and self.robot is not None else self.center
            return ViewTransform(ref, (w / 2, h / 2), scale, self.view_angle(), rect)
        xs, ys = zip(*self.plan)
        xmin, xmax = math.floor(min(xs)) - 4, math.ceil(max(xs)) + 4
        ymin, ymax = math.floor(min(ys)) - 2, math.ceil(max(ys)) + 4
        scale = min((w - 2 * MARGIN_X) / (xmax - xmin), (h - 2 * MARGIN_Y) / (ymax - ymin))
        x0 = (w - (xmax - xmin) * scale) / 2
        y0 = (h + (ymax - ymin) * scale) / 2
        rect = QRectF(x0, y0 - (ymax - ymin) * scale, (xmax - xmin) * scale,
                      (ymax - ymin) * scale)
        return ViewTransform((xmin, ymin), (x0, y0), scale, 0.0, rect)

    def draw_map(self, p):
        view = self.view_transform()
        point = view.point
        angle = view.angle
        upright = abs(angle) <= UPRIGHT
        compass = not upright or self.rotation.heading_up
        xmin, xmax, ymin, ymax = view.world_bounds()

        tick = 5 if (self.free_drive or self.live) and view.scale < 35 else 1
        if not upright:
            p.setClipRect(view.rect)
        p.setPen(QColor('#35495e'))
        for x in range(math.ceil(xmin / tick) * tick, math.floor(xmax) + 1, tick):
            p.drawLine(QLineF(point(x, ymin), point(x, ymax)))
        for y in range(math.ceil(ymin / tick) * tick, math.floor(ymax) + 1, tick):
            p.drawLine(QLineF(point(xmin, y), point(xmax, y)))
        p.setClipping(False)
        title = 'B2 odometry · metres' if self.live else 'Local map · metres'
        if not compass and not self.live:
            title += ' · ↑ North'
        if upright:
            # Tick numbers sit on the grid area's bottom and left edges; a turned map has no
            # such edges, so it shows a compass and the grid spacing instead.
            p.setPen(QColor('#a6b7c8'))
            for x in range(math.ceil(xmin / tick) * tick, math.floor(xmax) + 1, tick):
                p.drawText(point(x, ymin) + QPointF(-5, 16), str(x))
            for y in range(math.ceil(ymin / tick) * tick, math.floor(ymax) + 1, tick):
                p.drawText(point(xmin, y) + QPointF(-20, 5), str(y))
        else:
            title += f' · grid {tick} m'
        p.setPen(QColor('#a6b7c8'))
        p.drawText(QRectF(0, 1, self.width(), 24), Qt.AlignCenter, title)
        if self.free_drive:
            p.setPen(QPen(QColor(PLAN_COLOR), 2))
            p.setBrush(Qt.NoBrush)
            p.drawPolygon(QPolygonF([point(-ARENA_X, ARENA_Y), point(ARENA_X, ARENA_Y),
                                     point(ARENA_X, -ARENA_Y), point(-ARENA_X, -ARENA_Y)]))
        if self.obstacles:
            cells = tuple((ix, iy) for ix, iy in self.obstacles
                          if xmin - CELL_M <= ix * CELL_M <= xmax
                          and ymin - CELL_M <= iy * CELL_M <= ymax)
            if cells:
                # The visible cells often stay the same as the pose and returns change.
                # Cache their union in grid coordinates, independent of the view angle.
                origin = point(0, 0)
                c, s = view.cos * view.scale * CELL_M, view.sin * view.scale * CELL_M
                p.save()
                p.setWorldTransform(QTransform(c, -s, -s, -c, origin.x(), origin.y()), True)
                p.setPen(OBSTACLE_EDGE)
                p.setBrush(OBSTACLE_FILL)
                p.drawPath(_obstacle_path(cells))
                p.restore()
        labels = []      # (text, baseline anchor, colour, rank); drawn last, on top
        if self.plan:
            p.setPen(QPen(QColor(PLAN_COLOR), 7, Qt.DashLine))
            p.drawPolyline(QPolygonF([point(*xy) for xy in self.plan]))
        if len(self.observed) > 1:
            p.setPen(QPen(QColor(PATH_COLOR), 3))
            p.drawPolyline(QPolygonF([point(*xy) for xy in self.observed]))
        if self.plan:
            labels.append(('Start', point(*self.plan[0]) + QPointF(10, 16), '#c1d3e4', KEEP))
        if len(self.returns):
            p.setPen(QPen(QColor('#ffc76b'), 4, Qt.SolidLine, Qt.RoundCap))
            for x, y in self.returns:
                p.drawPoint(point(x, y))
        for index, xy in enumerate(self.scans, 1):
            center = point(*xy)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(SCAN_COLOR), 2))
            p.drawEllipse(center, 8, 8)
            labels.append((f'Scan {index}', center + QPointF(12, -10), SCAN_COLOR, KEEP))

        if self.robot is not None:
            x, y, yaw = self.robot
            self.draw_heading(p, point(x, y), yaw + angle, '#e5f1fc')
        markers = [] if self.show_robot_view or not self.indicator.isHidden() else None
        self.draw_tracks(p, point, labels, markers)
        if self.ghost is not None:
            self.draw_ghost(p, view, labels, markers)
        # Selected alert last so its pin sits on top of nearby ones.
        for row_id, event, rx, ry, yaw, px, py in sorted(
                self.events, key=lambda row: row[0] == self.selected_event):
            selected = row_id == self.selected_event
            if px is not None and py is not None:
                center = point(px, py)
                if markers is not None:
                    markers.append(center)
                color = PERSON_COLOR if selected else '#b68ca9'
                p.setPen(QColor(color))
                p.setBrush(QColor(color))
                radius = 7 if selected else 4
                p.drawEllipse(center, radius, radius)
                labels.append((f'Person #{event}' if selected else f'#{event}',
                               center + QPointF(10, -7), color, KEEP if selected else OTHER))
            if selected and None not in (rx, ry, yaw):
                center = point(rx, ry)
                self.draw_heading(p, center, yaw + angle, SCAN_COLOR)
                labels.append((f'B2 at #{event}', center + QPointF(12, 20), SCAN_COLOR, KEEP))
        label_boxes = self.draw_labels(p, labels)
        compass_box = self.draw_compass(p, angle) if compass else QRectF()
        if not self.indicator.isHidden():
            self._place_indicator(markers, compass)
        if self.show_robot_view:
            if self.robot is not None:
                markers.append(point(*self.robot[:2]))
            self._place_robot_view(markers, label_boxes, compass_box, angle)

    def draw_compass(self, p, angle):
        """Which way the map's north (+y) and east (+x) point on the turned screen."""
        c = QPointF(MARGIN_X + 40, MARGIN_Y + 50)
        p.setPen(QPen(QColor('#35495e'), 1))
        p.setBrush(LABEL_BG)
        p.drawEllipse(c, 28, 28)
        cos, sin = math.cos(angle), math.sin(angle)
        for label, screen, color, width in (('N', QPointF(-sin, -cos), '#ff8a80', 2.6),
                                            ('E', QPointF(cos, -sin), '#a6b7c8', 1.6)):
            p.setPen(QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap))
            tip = c + screen * 20
            p.drawLine(c, tip)
            side = QPointF(-screen.y(), screen.x())
            p.setBrush(QColor(color))
            p.drawPolygon(QPolygonF([tip + screen * 4, tip - screen * 4 + side * 4,
                                     tip - screen * 4 - side * 4]))
            p.drawText(c + screen * 36 + QPointF(-4, 5), label)
        anchor = c + QPointF(-30, 50)
        text = self.rotation.text()
        p.setPen(Qt.NoPen)
        p.setBrush(LABEL_BG)
        chip = label_rect(p.fontMetrics(), text, anchor)
        p.drawRoundedRect(chip, 3, 3)
        p.setPen(QColor('#a6b7c8'))
        p.drawText(anchor, text)
        return chip.united(QRectF(c.x() - 42, c.y() - 47, 94, 92))

    def draw_tracks(self, p, point, labels, markers):
        """Live people as dots with the path each has walked; a lost one's path fades out."""
        for track, event, state, distance, path, age in self.tracks:
            if not path:
                continue
            color = QColor(person_color(event, state))
            if age:
                color.setAlphaF(max(0.15, 0.6 * (1 - age / FADE_S)))
            if len(path) > 1:
                p.setPen(QPen(color, 2.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.setBrush(Qt.NoBrush)
                for segment in path_segments(path):
                    p.drawPolyline(QPolygonF([point(*xy) for xy in segment]))
            if age:
                continue
            head = point(*path[-1])
            if markers is not None:
                markers.append(head)
            p.setPen(QPen(QColor('#111d2a'), 1.5))
            p.setBrush(color)
            p.drawEllipse(head, 6, 6)
            text = track if distance is None else f'{track} · {distance:.1f} m'
            labels.append((text + TRACK_STATE_TEXT.get(state, ''), head + QPointF(9, 16),
                           color.name(), TRACK))

    def draw_ghost(self, p, view, labels, markers):
        """Dashed, faded stored path with start, end and alert markers."""
        ghost = self.ghost
        color = QColor(ghost.color)
        color.setAlphaF(GHOST_ALPHA)
        if not ghost.path.isEmpty():
            origin = view.point(0, 0)
            picture = ghost.render(view.scale, view.cos, view.sin)
            if picture is not None:
                image, (dx, dy) = picture
                p.drawImage(QPointF(origin.x() + dx, origin.y() + dy), image)
            else:
                c, s = view.cos * view.scale, view.sin * view.scale
                p.save()
                p.setWorldTransform(QTransform(c, -s, -s, -c, origin.x(), origin.y()), True)
                p.setPen(ghost.pen())
                p.setBrush(Qt.NoBrush)
                p.drawPath(ghost.path)
                p.restore()
        outline = QPen(QColor('#111d2a'), 1.5)
        if ghost.start is not None:
            start = view.point(*ghost.start)
            p.setPen(QPen(color, 2))
            p.setBrush(QColor('#111d2a'))
            p.drawEllipse(start, 5, 5)
            labels.append(('start', start + QPointF(8, -8), color.name(), OTHER))
            if markers is not None:
                markers.append(start)
        if ghost.alert_xy is not None:
            at = view.point(*ghost.alert_xy)
            p.setPen(outline)
            p.setBrush(QColor(PERSON_COLOR))
            p.drawPolygon(QPolygonF([at + QPointF(0, -7), at + QPointF(7, 0), at + QPointF(0, 7),
                                     at + QPointF(-7, 0)]))
        if ghost.end is not None:
            end = view.point(*ghost.end)
            p.setPen(outline)
            p.setBrush(QColor(ghost.color))
            p.drawRect(QRectF(end.x() - 5, end.y() - 5, 10, 10))
            labels.append((ghost.label, end + QPointF(9, 16), ghost.color, KEEP))
            if markers is not None:
                markers.append(end)

    @staticmethod
    def draw_labels(p, labels):
        """Draw text on dark chips; skip an optional label that would overlap a placed one."""
        metrics = p.fontMetrics()
        placed = []
        for text, anchor, color, rank in sorted(labels, key=lambda label: label[3]):
            rect = label_rect(metrics, text, anchor)
            if rank != KEEP and any(rect.intersects(other) for other in placed):
                continue
            placed.append(rect)
            p.setPen(Qt.NoPen)
            p.setBrush(LABEL_BG)
            p.drawRoundedRect(rect, 3, 3)
            p.setPen(QColor(color))
            p.drawText(anchor, text)
        return placed

    @staticmethod
    def draw_heading(p, center, yaw, color):
        x, y = math.cos(yaw), -math.sin(yaw)
        tip = center + QPointF(13 * x, 13 * y)
        tail = center - QPointF(5 * x, 5 * y)
        side = QPointF(-6 * y, 6 * x)
        p.setPen(QPen(QColor('#111d2a'), 1))
        p.setBrush(QColor(color))
        p.drawPolygon(QPolygonF([tip, tail + side, tail - side]))
        p.setPen(QColor(color))


def path_segments(path):
    """The runs of points between the breaks (None) of a track path; one point draws nothing."""
    segments, run = [], []
    for xy in path:
        if xy is None:
            segments.append(run)
            run = []
        else:
            run.append(xy)
    segments.append(run)
    return [s for s in segments if len(s) > 1]


@lru_cache(maxsize=8)
def _obstacle_path(cells):
    path = QPainterPath()
    for ix, iy in cells:
        path.addRect(ix, iy, 1, 1)
    return path.simplified()


def label_rect(metrics, text, anchor):
    """Chip around text drawn with its baseline starting at anchor."""
    return QRectF(metrics.boundingRect(text)).translated(anchor).adjusted(-3, -2, 3, 2)
