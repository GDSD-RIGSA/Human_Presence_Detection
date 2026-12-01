"""Operator view: sensor-relative positions, not a map or ground truth."""
import math

from python_qt_binding.QtCore import QLineF, QPointF, QRectF, Qt
from python_qt_binding.QtGui import QColor, QPainter, QPen, QPolygonF
from python_qt_binding.QtWidgets import QWidget

RANGE_M = 10
HALF_AZ_DEG = 60  # approximate boresight sector, not a detection boundary
STALE_S = 3.0
TRACK_COLORS = {'new': '#75cbff', 'ack': '#71dca7', 'false_alarm': '#b8c1cb'}


def radar_xy(transform, x, y):
    """Project a planar map track onto the horizontal radar forward/left axes."""
    q = transform.rotation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
    dx, dy = x - transform.translation.x, y - transform.translation.y
    c, s = math.cos(yaw), math.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy


class RadarPlot(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(310, 300)
        self.tracks = ()
        self.returns = ()
        self.status = 'Waiting for radar data'
        self.active_event = None

    def pixel(self, forward, left):
        scale = min((self.width() - 46) / (2 * RANGE_M), (self.height() - 62) / RANGE_M)
        return QPointF(self.width() / 2 - left * scale, self.height() - 32 - forward * scale)

    def paintEvent(self, _event):  # noqa: N802 - Qt override
        p = QPainter(self)
        try:
            self.draw_plot(p)
        finally:
            p.end()

    def draw_plot(self, p):
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor('#111d2a'))
        origin = self.pixel(0, 0)
        scale = origin.y() - self.pixel(1, 0).y()
        p.setPen(QPen(QColor('#42566a'), 1))
        p.setBrush(QColor('#192d40'))
        radius = RANGE_M * scale
        sector = QRectF(origin.x() - radius, origin.y() - radius, 2 * radius, 2 * radius)
        p.drawPie(sector, (90 - HALF_AZ_DEG) * 16, 2 * HALF_AZ_DEG * 16)
        p.setBrush(Qt.NoBrush)
        for meters in (2, 4, 6, 8, 10):
            radius = meters * scale
            p.drawArc(QRectF(origin.x() - radius, origin.y() - radius, 2 * radius, 2 * radius),
                      (90 - HALF_AZ_DEG) * 16, 2 * HALF_AZ_DEG * 16)
            p.drawText(QPointF(origin.x() + 5, origin.y() - radius + 13), f'{meters} m')
        p.drawLine(QLineF(origin, self.pixel(RANGE_M, 0)))
        p.setPen(QColor('#c1d3e4'))
        p.drawText(QRectF(0, 3, self.width(), 24), Qt.AlignCenter, '↑ Forward')
        p.drawText(QRectF(0, self.height() - 28, self.width(), 24), Qt.AlignCenter,
                   'Left          Radar          Right')
        p.setBrush(QColor('#c1d3e4'))
        p.drawEllipse(origin, 4, 4)
        if len(self.returns):
            dots = QPolygonF([self.pixel(x, y) for x, y in self.returns
                             if x >= 0 and x * x + y * y <= RANGE_M ** 2])
            p.setPen(QPen(QColor('#8b9ba9'), 2))
            p.drawPoints(dots)
        for forward, left, track, event, state in self.tracks:
            if forward < 0 or forward * forward + left * left > RANGE_M ** 2:
                continue
            center = self.pixel(forward, left)
            if event == self.active_event:
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor('#ffcf67'), 2))
                p.drawEllipse(center, 10, 10)
            color = QColor(TRACK_COLORS.get(state, TRACK_COLORS['new']))
            p.setPen(color)
            p.setBrush(color)
            p.drawEllipse(center, 5, 5)
            p.drawText(center + QPointF(12, -5), str(track))
        if self.status:
            box = QRectF(10, self.height() / 2 - 22, self.width() - 20, 44)
            p.fillRect(box, QColor('#111d2a'))
            p.setPen(QColor('#ffcf67'))
            p.drawText(box, Qt.AlignCenter | Qt.TextWordWrap, self.status)
