"""Top-down waypoint or live odometry view."""
import math

from python_qt_binding.QtCore import QLineF, QPointF, QRectF, Qt
from python_qt_binding.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from python_qt_binding.QtWidgets import QWidget

from rigsa_alpha.obstacle_grid import CELL_M
from rigsa_alpha.scenario import ARENA_X, ARENA_Y
from rigsa_alpha.track_paths import FADE_S

PLAN_COLOR = '#8192ab'
PATH_COLOR = '#66dbed'
SCAN_COLOR = '#ffc76b'
PERSON_COLOR = '#f4a1d7'
OBSTACLE_FILL = QColor(220, 112, 38, 90)    # translucent so returns and pins show through
OBSTACLE_EDGE = QColor(220, 112, 38, 200)
LABEL_BG = QColor(17, 29, 42, 215)
# One colour per person (by alert number) for live tracks and their paths; none of them is the
# orange of obstacles, the gold of radar returns, the cyan odometry trail or the pink alert pins.
TRACK_COLORS = ('#5aa9ff', '#5fd37f', '#b48cff', '#c6e85a', '#ff6b6b')
FALSE_ALARM_COLOR = '#8a96a3'
TRACK_STATE_TEXT = {'new': '', 'ack': ' · ACK', 'false_alarm': ' · FALSE ALARM'}
# Label ranks: 0 always drawn; higher ranks are placed in order and skipped where they would
# overlap a label already placed.
KEEP, TRACK, OTHER = 0, 1, 2
DRIVE_KEYS = {Qt.Key_W, Qt.Key_A, Qt.Key_S, Qt.Key_D,
              Qt.Key_Up, Qt.Key_Left, Qt.Key_Down, Qt.Key_Right}


class RoutePlot(QWidget):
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
        self.free_drive = False
        self.follow = True
        self.center = (0.0, 0.0)
        self.zoom = 2.0
        self.scale = 1.0
        self.drag = None
        self.keys = set()
        self.setFocusPolicy(Qt.StrongFocus)

    def drive_axes(self):
        keys = self.keys
        return (int(bool(keys & {Qt.Key_W, Qt.Key_Up}))
                - int(bool(keys & {Qt.Key_S, Qt.Key_Down})),
                int(bool(keys & {Qt.Key_A, Qt.Key_Left}))
                - int(bool(keys & {Qt.Key_D, Qt.Key_Right})))

    def keyPressEvent(self, event):  # noqa: N802 - Qt override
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
                self.follow = False
                x, y = self.center
                x, y = x - delta.x() / self.scale, y + delta.y() / self.scale
                self.center = ((x, y) if self.live else
                               (max(-ARENA_X, min(ARENA_X, x)),
                                max(-ARENA_Y, min(ARENA_Y, y))))
                self.update()
        else:
            super().mouseMoveEvent(event)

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

    def draw_map(self, p):
        if self.free_drive or self.live:
            if self.follow and self.robot is not None:
                self.center = self.robot[:2]
            scale = min((self.width() - 56) / (2 * ARENA_X),
                        (self.height() - 60) / (2 * ARENA_Y)) * self.zoom
            cx, cy = self.center
            xmin, xmax = cx - (self.width() - 56) / (2 * scale), cx + (
                self.width() - 56) / (2 * scale)
            ymin, ymax = cy - (self.height() - 60) / (2 * scale), cy + (
                self.height() - 60) / (2 * scale)
        else:
            xs, ys = zip(*self.plan)
            xmin, xmax = math.floor(min(xs)) - 4, math.ceil(max(xs)) + 4
            ymin, ymax = math.floor(min(ys)) - 2, math.ceil(max(ys)) + 4
            scale = min((self.width() - 56) / (xmax - xmin),
                        (self.height() - 60) / (ymax - ymin))
        self.scale = scale
        x0 = (self.width() - (xmax - xmin) * scale) / 2
        y0 = (self.height() + (ymax - ymin) * scale) / 2

        def point(x, y):
            return QPointF(x0 + (x - xmin) * scale, y0 - (y - ymin) * scale)

        tick = 5 if (self.free_drive or self.live) and scale < 35 else 1
        for x in range(math.ceil(xmin / tick) * tick, math.floor(xmax) + 1, tick):
            p.setPen(QColor('#35495e'))
            p.drawLine(QLineF(point(x, ymin), point(x, ymax)))
            p.setPen(QColor('#a6b7c8'))
            p.drawText(point(x, ymin) + QPointF(-5, 16), str(x))
        for y in range(math.ceil(ymin / tick) * tick, math.floor(ymax) + 1, tick):
            p.setPen(QColor('#35495e'))
            p.drawLine(QLineF(point(xmin, y), point(xmax, y)))
            p.setPen(QColor('#a6b7c8'))
            p.drawText(point(xmin, y) + QPointF(-20, 5), str(y))
        p.drawText(QRectF(0, 1, self.width(), 24), Qt.AlignCenter,
                   'B2 odometry · metres' if self.live else 'Local map · metres · ↑ North')
        if self.free_drive:
            p.setPen(QPen(QColor(PLAN_COLOR), 2))
            p.drawRect(QRectF(point(-ARENA_X, ARENA_Y), point(ARENA_X, -ARENA_Y)))
        cells = QPainterPath()
        for ix, iy in self.obstacles:
            x, y = ix * CELL_M, iy * CELL_M
            if xmin - CELL_M <= x <= xmax and ymin - CELL_M <= y <= ymax:
                cells.addRect(QRectF(point(x, y + CELL_M), point(x + CELL_M, y)))
        if not cells.isEmpty():
            # Merge adjacent 40 cm cells into one outlined area instead of separate squares.
            p.setPen(QPen(OBSTACLE_EDGE, 1))
            p.setBrush(OBSTACLE_FILL)
            p.drawPath(cells.simplified())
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
            self.draw_heading(p, point(x, y), yaw, '#e5f1fc')
        self.draw_tracks(p, point, labels)
        # Selected alert last so its pin sits on top of nearby ones.
        for row_id, event, rx, ry, yaw, px, py in sorted(
                self.events, key=lambda row: row[0] == self.selected_event):
            selected = row_id == self.selected_event
            if px is not None and py is not None:
                center = point(px, py)
                color = PERSON_COLOR if selected else '#b68ca9'
                p.setPen(QColor(color))
                p.setBrush(QColor(color))
                radius = 7 if selected else 4
                p.drawEllipse(center, radius, radius)
                labels.append((f'Person #{event}' if selected else f'#{event}',
                               center + QPointF(10, -7), color, KEEP if selected else OTHER))
            if selected and None not in (rx, ry, yaw):
                center = point(rx, ry)
                self.draw_heading(p, center, yaw, SCAN_COLOR)
                labels.append((f'B2 at #{event}', center + QPointF(12, 20), SCAN_COLOR, KEEP))
        self.draw_labels(p, labels)

    def draw_tracks(self, p, point, labels):
        """Live people as dots with the path each has walked; a lost one's path fades out."""
        for track, event, state, distance, path, age in self.tracks:
            if not path:
                continue
            color = QColor(FALSE_ALARM_COLOR if state == 'false_alarm'
                           else TRACK_COLORS[(event - 1) % len(TRACK_COLORS)])
            if age:
                color.setAlphaF(max(0.15, 0.6 * (1 - age / FADE_S)))
            if len(path) > 1:
                p.setPen(QPen(color, 2.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.setBrush(Qt.NoBrush)
                p.drawPolyline(QPolygonF([point(*xy) for xy in path]))
            if age:
                continue
            head = point(*path[-1])
            p.setPen(QPen(QColor('#111d2a'), 1.5))
            p.setBrush(color)
            p.drawEllipse(head, 6, 6)
            text = track if distance is None else f'{track} · {distance:.1f} m'
            labels.append((text + TRACK_STATE_TEXT.get(state, ''), head + QPointF(9, 16),
                           color.name(), TRACK))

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


def label_rect(metrics, text, anchor):
    """Chip around text drawn with its baseline starting at anchor."""
    return QRectF(metrics.boundingRect(text)).translated(anchor).adjusted(-3, -2, 3, 2)
