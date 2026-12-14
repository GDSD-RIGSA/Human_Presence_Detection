"""Small telemetry-only B2 model. Coordinates are metres, +x forward and +y to the left."""
import math
import time
from functools import lru_cache
from typing import NamedTuple, Optional

import numpy as np
from python_qt_binding.QtCore import (
    QLineF, QObject, QPointF, QRectF, QRunnable, Qt, QThreadPool, QTimer, Signal,
)
from python_qt_binding.QtGui import (
    QBrush, QColor, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF,
)
from python_qt_binding.QtWidgets import QWidget

from rigsa_alpha.b2_model import load_b2_model
from rigsa_alpha.motion_state import COLORS, MOVE_SPEED, TITLES, TURN_YAW

WIDTH, HEIGHT = 208, 164                       # logical pixels, also used on HiDPI
STALE_NS = 1_000_000_000
FRAME_NS = math.ceil(1e9 / 15)
STANDING_HEIGHT = 0.524                        # neutral model, not an estimate from odometry z
CONTACT_FORCE = 20                             # indicative load threshold; not a calibrated N
LOADED, UNLOADED = '#5fd797', '#e3b26d'
VELOCITY, TURN = '#65ddf0', '#f4ad62'

SCALE = 71
ELEVATION = math.radians(25)
SIN_EL, COS_EL = math.sin(ELEVATION), math.cos(ELEVATION)
CAMERA = np.array(((1, 0, 0), (0, SIN_EL, COS_EL), (0, -COS_EL, SIN_EL)))
LIGHT = np.array((-.35, .76, .55))
LIGHT /= np.linalg.norm(LIGHT)
YAW_STEP, TILT_STEP, HEIGHT_STEP = math.radians(1), math.radians(.5), .01
SHADE_COUNT = 16


class Sample(NamedTuple):
    yaw: float
    roll: float
    pitch: float
    height: Optional[float] = None
    forces: tuple = ()
    mode: Optional[int] = None
    gait: Optional[int] = None
    q: Optional[tuple] = None     # Unitree FR, FL, RR, RL; hip, thigh, calf radians


class Frame(NamedTuple):
    sample: Optional[Sample]
    yaw: float
    vx: float           # map-frame velocity, not yet rotated by the map view
    vy: float
    turn: float
    motion: str
    stale: bool


def sport_sample(msg):
    """Extract body telemetry. SportModeState does not report motor joint angles."""
    roll, pitch, yaw = msg.imu_state.rpy
    if not all(map(math.isfinite, (roll, pitch, yaw))):
        return None
    height = msg.body_height
    # B2 firmware in the field recordings leaves every foot force at zero even while parked.
    forces = tuple(msg.foot_force) if any(msg.foot_force) else ()
    return Sample(yaw, roll, pitch, height if math.isfinite(height) and 0 < height < 1 else None,
                  forces, msg.mode, msg.gait_type)


def tf_sample(q, yaw):
    """Use TF orientation only; odometry z can drift or be forced to zero by the relay."""
    x, y, z, w = q.x, q.y, q.z, q.w
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1., min(1., 2 * (w * y - z * x))))
    return Sample(yaw, roll, pitch)


def rotate_xy(x, y, angle):
    c, s = math.cos(angle), math.sin(angle)
    return c * x - s * y, s * x + c * y


def _ground(x, y):
    return QPointF(WIDTH / 2 + SCALE * x, 94 - SCALE * SIN_EL * y)


_GRID_EDGE = 1.04
_GRID = tuple(line for x in (i * .26 for i in range(-4, 5)) for line in (
    QLineF(_ground(x, -_GRID_EDGE), _ground(x, _GRID_EDGE)),
    QLineF(_ground(-_GRID_EDGE, x), _ground(_GRID_EDGE, x))))


def _camera(yaw, roll, pitch):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    attitude = np.array(((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
                         (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
                         (-sp, cp * sr, cp * cr)))
    return CAMERA @ attitude


class MeshPainter:
    """Project and shade the visible mesh faces before issuing software draw calls."""

    def __init__(self):
        self.model = load_b2_model()
        extras = [QColor(code).getRgb() for code in (UNLOADED, LOADED)]
        materials = np.vstack((self.model.materials, extras))
        self._contact_material = len(self.model.materials)
        shades = np.round(np.linspace(.45, 1.12, SHADE_COUNT)[:, None] * materials[:, None, :3])
        bright = np.clip(shades, 0, 255).astype('uint8')
        grey = np.rint(bright @ (.22, .49, .15)).astype('uint8')
        self._brushes = (
            tuple(QBrush(QColor(*rgb)) for rgb in bright.reshape(-1, 3).tolist()),
            tuple(QBrush(QColor(g, g, g)) for g in grey.ravel().tolist()))
        # PyQt5 exposes QPolygonF's writable array of QPointF (two qreal doubles on x64).
        # Fill one reusable triangle without allocating three Python QPointFs per face.
        self._triangle = QPolygonF((QPointF(),) * 3)
        storage = self._triangle.data()
        storage.setsize(3 * 2 * np.dtype('float64').itemsize)
        self._coords = np.frombuffer(storage, dtype='float64').reshape(3, 2)

    def draw(self, p, yaw, roll, pitch, height, q, forces, dim):
        vertices, normals = self.model.posed_mesh(q)
        camera = _camera(yaw, roll, pitch)
        front = np.flatnonzero(normals @ camera[2] > 0)
        faces = self.model.faces[front]
        xyz = vertices @ camera.T
        order = np.argsort(xyz[:, 2][faces].sum(axis=1), kind='stable')
        front, faces = front[order], faces[order]
        xyz[:, 0] = WIDTH / 2 + SCALE * xyz[:, 0]
        xyz[:, 1] = 94 - SCALE * (xyz[:, 1] + COS_EL * height)
        triangles = xyz[:, :2][faces]
        lit = np.clip(normals[front] @ (LIGHT @ camera), 0, 1)
        shade = np.rint(lit * (SHADE_COUNT - 1)).astype(np.intp)
        material = self.model.face_material[front]
        if forces and not dim:
            contacts = self.model.contacts[front]
            contact_faces = contacts >= 0
            loaded = np.asarray(forces) >= CONTACT_FORCE
            material[contact_faces] = self._contact_material + loaded[contacts[contact_faces]]
        inks = (material * SHADE_COUNT + shade).tolist()
        brushes = self._brushes[dim]
        p.setPen(Qt.NoPen)
        last = -1
        for points, ink in zip(triangles, inks):
            if ink != last:
                p.setBrush(brushes[ink])
                last = ink
            self._coords[:] = points
            p.drawConvexPolygon(self._triangle)


class _MeshResult(QObject):
    ready = Signal(object, QImage)


class _MeshJob(QRunnable):
    """Render into a private image; never paint a QWidget or a pixmap off the GUI thread."""

    def __init__(self, mesh, key, forces, result):
        super().__init__()
        self.mesh, self.key, self.forces, self.result = mesh, key, forces, result

    def run(self):
        self.result.ready.emit(self.key, _render_mesh(self.mesh, self.key, self.forces))


def _render_mesh(mesh, key, forces):
    yaw, roll, pitch, height, q, _, dim, dpr = key
    image = QImage(math.ceil(WIDTH * dpr), math.ceil(HEIGHT * dpr),
                   QImage.Format_ARGB32_Premultiplied)
    image.setDevicePixelRatio(dpr)
    image.fill(Qt.transparent)
    p = QPainter(image)
    try:
        p.setClipRect(QRectF(5, 23, WIDTH - 10, 106))
        mesh.draw(p, yaw, roll, pitch, height, q, forces, dim)
    finally:
        p.end()
    return image


@lru_cache(maxsize=64)
def _ink(code, dim):
    color = QColor(code)
    if dim:
        grey = round(.27 * color.red() + .60 * color.green() + .13 * color.blue())
        color = QColor(grey, grey, grey)
    return color


@lru_cache(maxsize=32)
def _stroke(code, dim, width):
    return QPen(_ink(code, dim), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)


def _font(size, bold=False):
    font = QFont('Sans Serif')
    font.setPixelSize(size)
    font.setBold(bold)
    return font


class RobotView(QWidget):
    """Mouse-transparent card with a cached software image, independent of map paint rate."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setFixedSize(WIDTH, HEIGHT)
        self.setAccessibleName('B2 posture and motion preview')
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.NoFocus)
        self.hide()
        self.frame = Frame(None, 0., 0., 0., 0., 'UNKNOWN', False)
        self.map_angle = 0.
        self._rendered = None
        self._image = QPixmap()
        self._plate = QPixmap()
        self._plate_key = None
        self._mesh_layer = QImage()
        self._mesh_key = self._mesh_request = None
        self._mesh_pending = False
        self._mesh = MeshPainter()
        self._mesh_result = _MeshResult()
        self._mesh_result.ready.connect(self._mesh_ready, Qt.QueuedConnection)
        self._mesh_start = QTimer(self)
        self._mesh_start.setSingleShot(True)
        self._mesh_start.timeout.connect(self._start_mesh)
        self._painted_ns = -FRAME_NS
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.timeout.connect(self.update)
        self._small = _font(11)
        self._heading = _font(11, True)

    def set_frame(self, frame):
        if frame != self.frame:
            self.frame = frame
            self.update()

    def set_map_angle(self, angle):
        if angle != self.map_angle:
            self.map_angle = angle
            self.update()

    def showEvent(self, event):  # noqa: N802 - Qt override
        super().showEvent(event)
        # A newer request may have been held while the card was hidden.
        if self._mesh_request is not None:
            self._queue_mesh()

    def paintEvent(self, _event):  # noqa: N802 - Qt override
        dpr = self.devicePixelRatioF()
        target = self.frame, self.map_angle, dpr
        if self._rendered != target:
            now = time.monotonic_ns()
            if self._image.isNull() or now - self._painted_ns >= FRAME_NS:
                if self._image.isNull() or self._image.devicePixelRatioF() != dpr:
                    w, h = math.ceil(WIDTH * dpr), math.ceil(HEIGHT * dpr)
                    self._image, self._plate = QPixmap(w, h), QPixmap(w, h)
                    self._image.setDevicePixelRatio(dpr)
                    self._plate.setDevicePixelRatio(dpr)
                    self._plate_key = None
                self._render_frame(self.frame, self.map_angle)
                self._request_mesh(self.frame, self.map_angle, dpr)
                self._rendered, self._painted_ns = target, now
            elif not self._timer.isActive():
                self._timer.start(math.ceil((FRAME_NS - now + self._painted_ns) / 1e6))
        painter = QPainter(self)
        try:
            painter.drawPixmap(0, 0, self._image)
            # Keep the last image during a DPI change; Qt scales it to the new screen.
            painter.drawImage(0, 0, self._mesh_layer)
        finally:
            painter.end()

    def _render_frame(self, frame, angle):
        sample = frame.sample
        dim = frame.stale or sample is None
        status = 'STALE' if frame.stale else TITLES[frame.motion] if sample else 'Waiting for B2'
        mode = (f'Mode {sample.mode} · Gait {sample.gait}'
                if sample and sample.mode is not None else '')
        height = f'{sample.height:.2f} m' if sample and sample.height is not None else 'Height —'
        has_joints = sample is not None and sample.q is not None
        key = dim, status, COLORS[frame.motion], mode, height, has_joints
        if key != self._plate_key:
            self._draw_plate(*key)
            self._plate_key = key
        p = QPainter(self._image)
        try:
            p.setCompositionMode(QPainter.CompositionMode_Source)
            p.drawPixmap(0, 0, self._plate)
            p.setCompositionMode(QPainter.CompositionMode_SourceOver)
            p.setRenderHint(QPainter.Antialiasing)
            p.setClipRect(QRectF(5, 23, WIDTH - 10, 106))
            self._draw_ground(p, frame, angle, dim)
        finally:
            p.end()

    def _request_mesh(self, frame, angle, dpr):
        sample = frame.sample
        yaw = frame.yaw + angle
        roll, pitch = (sample.roll, sample.pitch) if sample else (0., 0.)
        height = sample.height if sample and sample.height is not None else STANDING_HEIGHT
        q, forces = (sample.q, sample.forces) if sample else (None, ())
        dim = frame.stale or sample is None
        key = yaw, roll, pitch, height, q, tuple(f >= CONTACT_FORCE for f in forces), dim, dpr
        self._mesh_request = key, forces
        if self._mesh_key is None:
            # First show (including a synchronous grab) has no previous raster to display.
            # Pay for one mesh here; subsequent poses and DPI changes use the worker.
            self._mesh_layer = _render_mesh(self._mesh, key, forces)
            self._mesh_key = key
        else:
            self._queue_mesh()

    def _queue_mesh(self):
        if self._mesh_pending:
            return                          # one job in flight, newer frames replace the request
        key = self._mesh_request[0]
        if key[-1] != self.devicePixelRatioF():
            return                          # the next paint will request the new DPI
        yaw, roll, pitch, height = key[:4]
        y0, r0, p0, h0 = self._mesh_key[:4]
        if (key[4:] == self._mesh_key[4:]
                and abs(math.remainder(yaw - y0, math.tau)) < YAW_STEP
                and max(abs(roll - r0), abs(pitch - p0)) < TILT_STEP
                and abs(height - h0) < HEIGHT_STEP):
            return
        self._mesh_pending = True
        self._mesh_start.start(0)            # let the map finish its paint before starting the job

    def _start_mesh(self):
        key, forces = self._mesh_request
        QThreadPool.globalInstance().start(_MeshJob(self._mesh, key, forces, self._mesh_result))

    def _mesh_ready(self, key, image):
        self._mesh_pending = False
        dpr = self.devicePixelRatioF()
        if key[-1] == dpr:
            self._mesh_key, self._mesh_layer = key, image
            self.update()
        if self.isVisible():
            self._queue_mesh()

    def _draw_plate(self, dim, status, status_color, mode, height, has_joints):
        self._plate.fill(Qt.transparent)
        p = QPainter(self._plate)
        try:
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(QColor('#566372' if dim else '#4c657d'), 1))
            p.setBrush(QColor('#191e24' if dim else '#142332'))
            p.drawRoundedRect(QRectF(.5, .5, WIDTH - 1, HEIGHT - 1), 8, 8)
            p.setRenderHint(QPainter.Antialiasing, False)
            p.setPen(_stroke('#2c4257', dim, 1))
            p.drawLines(_GRID)
            p.setFont(self._heading)
            self._caption(p, 8, 3, 83, 'B2 · 3D VIEW', '#c6d5e4', dim)
            self._caption(p, 91, 3, WIDTH - 99, status, status_color, dim, Qt.AlignRight)
            p.setPen(QColor('#354352'))
            p.drawLine(8, 130, WIDTH - 8, 130)
            p.setFont(self._small)
            self._caption(p, 8, 133, WIDTH - 16, mode, '#cad8e6', dim)
            self._caption(p, 8, 133, WIDTH - 16, height, '#cad8e6', dim, Qt.AlignRight)
            legs = ('Legs: measured joint angles' if has_joints
                    else 'Legs: standing pose (no joint data)')
            self._caption(p, 8, 147, WIDTH - 16, legs, '#a8b7c8', dim)
        finally:
            p.end()

    @staticmethod
    def _caption(p, x, y, width, text, color, dim, align=Qt.AlignLeft):
        p.setPen(_ink(color, dim))
        p.drawText(QRectF(x, y, width, 15), align | Qt.AlignVCenter, text)

    @staticmethod
    def _draw_ground(p, frame, angle, dim):
        yaw = frame.yaw + angle

        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 72))
        c, s = math.cos(yaw), math.sin(yaw)
        shadow = [_ground(c * x - s * y, s * x + c * y) for x, y in
                  ((-.60, -.28), (.58, -.28), (.58, .28), (-.60, .28))]
        p.drawPolygon(QPolygonF(shadow))
        if not dim:
            _draw_motion(p, frame, angle)


def _draw_motion(p, frame, angle):
    speed = math.hypot(frame.vx, frame.vy)
    if speed >= MOVE_SPEED:
        x, y = rotate_xy(frame.vx / speed, frame.vy / speed, angle)
        length = min(1.14, .74 + .65 * speed)
        _arrow(p, [_ground(.31 * x, .31 * y), _ground(length * x, length * y)], VELOCITY)
    if abs(frame.turn) >= TURN_YAW:
        span = math.copysign(min(2.4, 1.2 + abs(frame.turn)), frame.turn)
        start = -math.pi / 2 - span / 2
        steps = (start + i * span / 10 for i in range(11))
        _arrow(p, [_ground(.86 * math.cos(a), .86 * math.sin(a)) for a in steps], TURN)


def _arrow(p, points, code):
    color = _ink(code, False)
    p.setPen(_stroke(code, False, 2))
    p.drawPolyline(QPolygonF(points))
    tip, prev = points[-1], points[-2]
    delta = tip - prev
    unit = delta / math.hypot(delta.x(), delta.y())
    cross = QPointF(-unit.y(), unit.x())
    back = tip - unit * 7
    p.setPen(Qt.NoPen)
    p.setBrush(color)
    p.drawPolygon(QPolygonF([tip, back + cross * 3.4, back - cross * 3.4]))
