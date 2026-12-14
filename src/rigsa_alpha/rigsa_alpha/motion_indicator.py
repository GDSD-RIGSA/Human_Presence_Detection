"""Corner badge on the live map: what the B2 is doing and what the detector can see meanwhile."""
import math

from python_qt_binding.QtCore import QPointF, QRectF, Qt, Signal
from python_qt_binding.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from python_qt_binding.QtWidgets import QFrame, QGridLayout, QLabel, QWidget

from rigsa_alpha.motion_state import (COLORS, MOVING, PARKED, PARK_YAW, PIVOTING, ROTATING,
                                      UNKNOWN, MotionView)

WIDTH = 350
ICON_PX = 48
PICTURE_PX = 72
BODY = QColor('#c1d3e4')


def arc_arrow(p, center, radius, start_deg, span_deg):
    """Arc from start_deg turning span_deg (Qt angles, counter-clockwise positive) with a head."""
    rect = QRectF(center.x() - radius, center.y() - radius, 2 * radius, 2 * radius)
    p.setBrush(Qt.NoBrush)
    p.drawArc(rect, round(start_deg * 16), round(span_deg * 16))
    end = math.radians(start_deg + span_deg)
    tip = QPointF(center.x() + radius * math.cos(end), center.y() - radius * math.sin(end))
    sign = 1 if span_deg > 0 else -1
    tangent = QPointF(-sign * math.sin(end), -sign * math.cos(end))
    normal = QPointF(-tangent.y(), tangent.x())
    base = tip - tangent * 5
    head = QPolygonF([tip + tangent * 4, base + normal * 4.5, base - normal * 4.5])
    p.setBrush(p.pen().color())
    p.drawPolygon(head)


def straight_arrow(p, start, end):
    p.drawLine(start, end)
    dx, dy = end.x() - start.x(), end.y() - start.y()
    length = math.hypot(dx, dy) or 1.0
    tangent = QPointF(dx / length, dy / length)
    normal = QPointF(-tangent.y(), tangent.x())
    base = end - tangent * 6
    p.setBrush(p.pen().color())
    p.drawPolygon(QPolygonF([end + tangent * 3, base + normal * 5, base - normal * 5]))


class StateIcon(QWidget):
    """One pictogram per state: P, straight arrow, circular arrow, curved arrow."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(ICON_PX, ICON_PX)
        self.state = UNKNOWN
        self.turn = 1   # +1 turning left (counter-clockwise), -1 right

    def paintEvent(self, _event):  # noqa: N802 - Qt override
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.Antialiasing)
            color = QColor(COLORS[self.state])
            c = QPointF(ICON_PX / 2, ICON_PX / 2)
            p.setPen(Qt.NoPen)
            p.setBrush(color)
            rect = QRectF(2, 2, ICON_PX - 4, ICON_PX - 4)
            if self.state == PARKED:
                p.drawRoundedRect(rect, 10, 10)
            else:
                p.drawEllipse(rect)
            white = QPen(QColor('white'), 3.4, Qt.SolidLine, Qt.RoundCap)
            p.setPen(white)
            if self.state == PARKED:
                p.setFont(QFont(self.font().family(), 24, QFont.Bold))
                p.drawText(rect, Qt.AlignCenter, 'P')
            elif self.state == MOVING:
                straight_arrow(p, c + QPointF(0, 13), c + QPointF(0, -12))
            elif self.state == ROTATING:
                arc_arrow(p, c, 12, 60 if self.turn > 0 else 120, 260 * self.turn)
            elif self.state == PIVOTING:
                # a path that bends away from straight ahead
                side = -self.turn
                arc_arrow(p, c + QPointF(side * 11, 12), 11, 0 if side < 0 else 180,
                          90 * -side)
            else:
                p.setFont(QFont(self.font().family(), 24, QFont.Bold))
                p.drawText(rect, Qt.AlignCenter, '?')
        finally:
            p.end()


class DirectionPicture(QWidget):
    """The B2 seen from above, nose up, with where it travels and which way it turns."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(PICTURE_PX, PICTURE_PX)
        self.view = None

    def paintEvent(self, _event):  # noqa: N802 - Qt override
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.Antialiasing)
            c = QPointF(PICTURE_PX / 2, PICTURE_PX / 2 + 2)
            view = self.view
            color = QColor(view.color if view else COLORS[UNKNOWN])
            body = QRectF(c.x() - 8, c.y() - 14, 16, 28)
            p.setPen(QPen(QColor('#111d2a'), 1))
            p.setBrush(BODY if view and view.state != UNKNOWN else QColor('#6f7d8c'))
            p.drawRoundedRect(body, 4, 4)
            p.setBrush(QColor('#111d2a'))
            p.drawPolygon(QPolygonF([QPointF(c.x(), c.y() - 13), QPointF(c.x() - 4, c.y() - 7),
                                     QPointF(c.x() + 4, c.y() - 7)]))
            if view is None:
                return
            if view.state in (ROTATING, PIVOTING) and abs(view.yaw_rate) >= PARK_YAW:
                p.setPen(QPen(color, 3, Qt.SolidLine, Qt.RoundCap))
                left = view.yaw_rate > 0
                arc_arrow(p, c, 28, 20 if left else 160, 140 if left else -140)
            if view.heading is not None:
                reach = 18 + 8 * min(view.speed, 1.5)
                tip = c + QPointF(-math.sin(view.heading), -math.cos(view.heading)) * reach
                p.setPen(QPen(color, 3.4, Qt.SolidLine, Qt.RoundCap))
                straight_arrow(p, c, tip)
        finally:
            p.end()


def picture_features(view):
    direction = view.heading
    turn = (math.copysign(1, view.yaw_rate)
            if view.state in (ROTATING, PIVOTING) and abs(view.yaw_rate) >= PARK_YAW else 0)
    return view.state, direction, min(view.speed, 1.5) if direction is not None else 0, turn


class MotionIndicator(QFrame):
    """Overlay for a map corner; passes mouse input through to the map beneath."""

    resized = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('motion_indicator')
        self.setStyleSheet('QFrame#motion_indicator { background: rgba(17, 29, 42, 226); '
                           'border: 1px solid #35495e; border-radius: 8px; } '
                           'QLabel { background: transparent; }')
        self.view = None
        self.icon = StateIcon()
        self.picture = DirectionPicture()
        self.title = QLabel()
        self.title.setFont(QFont(self.font().family(), 14, QFont.Bold))
        self.speed = QLabel()
        self.direction = QLabel()
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        for label in (self.speed, self.direction):
            label.setFont(QFont(self.font().family(), 10))
            label.setStyleSheet('color: #dbe6f1')
        self.hint.setFont(QFont(self.font().family(), 9))
        self.hint.setStyleSheet('color: #a6b7c8')
        grid = QGridLayout(self)
        grid.setContentsMargins(10, 8, 10, 8)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(1)
        grid.addWidget(self.icon, 0, 0, 3, 1, Qt.AlignTop)
        grid.addWidget(self.title, 0, 1)
        grid.addWidget(self.speed, 1, 1)
        grid.addWidget(self.direction, 2, 1)
        grid.addWidget(self.picture, 0, 2, 3, 1, Qt.AlignTop)
        grid.addWidget(self.hint, 3, 0, 1, 3)
        grid.setColumnStretch(1, 1)
        self.setFixedWidth(WIDTH)
        for widget in (self, *self.findChildren(QWidget)):
            widget.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.show_motion(None)

    def show_motion(self, view):
        """Show a MotionView; None means no motion data. Only changed parts are touched."""
        if view is None:
            view = MotionView(UNKNOWN, 'Motion unknown', COLORS[UNKNOWN], '', '',
                              'No B2 velocity or odometry', None, 0.0, 0.0)
        old = self.view
        if view == old:
            return
        self.view = view
        relayout = old is None or view.hint != old.hint
        for label, text in ((self.speed, view.speed_text), (self.direction, view.direction_text),
                            (self.hint, view.hint)):
            previous = label.text()
            if text != previous:
                label.setText(text)
            if old is None or bool(text) != bool(previous):
                label.setVisible(bool(text))
                relayout = True
        if old is None or view.title != old.title:
            self.title.setText(view.title)
        if old is None or view.color != old.color:
            self.title.setStyleSheet(f'color: {view.color}')
        turn = 1 if view.yaw_rate >= 0 else -1
        if view.state != self.icon.state or (view.state in (ROTATING, PIVOTING)
                                             and turn != self.icon.turn):
            self.icon.state, self.icon.turn = view.state, turn
            self.icon.update()
        self.picture.view = view
        if old is None or picture_features(view) != picture_features(old):
            self.picture.update()
        if relayout:
            self._fit_height()

    def fit_width(self, available):
        width = min(WIDTH, available)
        if width != self.width():
            self.setFixedWidth(width)
            self._fit_height()

    def _fit_height(self):
        height = self.layout().totalHeightForWidth(self.width())
        if height != self.height():
            self.setFixedHeight(height)
            self.resized.emit()
