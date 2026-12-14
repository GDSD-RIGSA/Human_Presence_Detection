"""Driver for a real TI AWR1443BOOST running the mmWave SDK 2.x out-of-box demo (xWR14xx).

Sends a .cfg (saved from TI's mmWave Demo Visualizer) to the CLI port, then reads the binary frames
from the data port and publishes the detected points like radar_sim does.

Parameters: cli_port (/dev/ttyACM0, 115200), data_port (/dev/ttyACM1, 921600), radar_cfg (path to
            the .cfg), clutter_removal (true, false, auto), motion_topic (/sportmodestate for auto)
Publishes:  /radar/points     sensor_msgs/PointCloud2 in radar_link: x, y, z, intensity (dB),
                              velocity (m/s), clutter_removal (0 off, 1 on, 0.5 unconfirmed)
            /operator/status  std_msgs/String (JSON) for the operator panel footer

TI's radar frame is x right, y forward (boresight), z up; radar_link is x forward, y left, z up.
"""
from collections import deque
import json
import math
import struct
import threading
import time

import numpy as np
import rclpy
import serial
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.exceptions import NoTypeSupportImportedException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.type_support import check_for_type_support
from rosidl_generator_py.import_type_support_impl import UnsupportedTypeSupport
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String

from rigsa_alpha.common import CLOUD_FIELDS, make_cloud, spin

MAGIC = b'\x02\x01\x04\x03\x06\x05\x08\x07'
TLV_DETECTED_POINTS = 1
C = 299792458.0
RADAR_FIELDS = (*CLOUD_FIELDS, 'clutter_removal')
MOTION_LEASE = 0.5
PARKED_DWELL = 1.0
SWITCH_INTERVAL = 0.5
CLI_TIMEOUT = 1.0


class _AutoClutter:
    """Shared motion, command and frame state; no serial I/O while holding the lock."""

    def __init__(self):
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.last_motion = -math.inf
        self.parked_since = None
        self.want_on = False
        self.sent_on = False
        self.last_switch = -math.inf
        self.reason = 'motion stale'
        self.error = None
        self.tag = 0.0
        self.ack_at = math.inf
        self.frames_to_skip = 0
        self.last_frame_epoch = -math.inf

    def _expire_motion(self, now):
        if now - self.last_motion >= MOTION_LEASE:
            self.parked_since = None
            self.want_on = False
            self.reason = 'motion stale'

    def motion(self, vx, vy, yaw, now):
        if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(yaw)):
            return
        speed = math.hypot(vx, vy + yaw * 0.34)  # radar is 0.34 m ahead of the base
        with self.lock:
            if self.error is not None:
                return
            was_on = self.want_on
            self._expire_motion(now)
            self.last_motion = now
            if speed < 0.05 and abs(yaw) < 0.05:
                self.reason = 'parked'
                if self.parked_since is None:
                    self.parked_since = now
                if now - self.parked_since >= PARKED_DWELL:
                    self.want_on = True
            else:
                self.parked_since = None
                if speed > 0.08 or abs(yaw) > 0.1:
                    self.want_on = False
                if not self.want_on:
                    self.reason = 'moving'
            if self.want_on != was_on:
                self.wake.set()

    def command(self, now, awaiting_reply):
        """Reserve the next command and put subsequent clouds in transition."""
        with self.lock:
            self._expire_motion(now)
            if self.want_on == self.sent_on:
                return None
            if self.want_on and (awaiting_reply or now - self.last_switch < SWITCH_INTERVAL):
                return None
            self.sent_on = self.want_on
            self.last_switch = now
            self.tag = 0.5
            self.ack_at = math.inf
            return self.sent_on

    def wait_time(self, now):
        with self.lock:
            if self.sent_on:
                return max(0.0, self.last_motion + MOTION_LEASE - now)
            if self.want_on:
                return max(0.0, self.last_switch + SWITCH_INTERVAL - now)
            return None

    def acknowledged(self, on, now):
        with self.lock:
            self.sent_on = on
            self.ack_at = now
            # The first packet can be in flight at Done. Skip it and one more full frame.
            self.frames_to_skip = 2
            self.last_frame_epoch = now

    def fail(self, text, *, confirmed_off=False):
        with self.lock:
            self.error = text
            self.tag = 0.0 if confirmed_off else 0.5
            self.ack_at = math.inf

    def frame_tag(self, uart_idle_at, period):
        with self.lock:
            if self.tag == 0.5 and uart_idle_at > max(self.ack_at, self.last_frame_epoch):
                self.last_frame_epoch = uart_idle_at
                if self.frames_to_skip:
                    self.frames_to_skip -= 1
                elif uart_idle_at >= self.ack_at + period:
                    # Do not confirm on a batch sharing a UART idle observation.
                    self.tag = float(self.sent_on)
            return self.tag

    def status(self, now):
        with self.lock:
            self._expire_motion(now)
            return self.tag, self.reason, self.error


def _cli_result(line):
    """Parse a complete TI CLI terminal line, not echoes or diagnostic text."""
    line = line.replace(b'mmwDemo:/>', b'').strip()
    if line == b'Done':
        return True
    word, _, rest = line.partition(b' ')
    if ((word == b'Error' and rest.lstrip(b'-').isdigit())
            or line.endswith((b' is not recognized as a CLI command', b' is not recognized'))):
        return False
    return None


def _cli_text(reply):
    return ' | '.join(line.strip() for line in
                      reply.decode(errors='replace').replace('mmwDemo:/>', '').splitlines()
                      if line.strip()) or 'no reply'


class RadarDriver(Node):
    def __init__(self):
        super().__init__('rigsa_radar_driver')
        self.declare_parameter('cli_port', '/dev/ttyACM0')
        self.declare_parameter('data_port', '/dev/ttyACM1')
        self.declare_parameter('radar_cfg', '')
        self.declare_parameter('motion_topic', '/sportmodestate')
        descriptor = ParameterDescriptor(read_only=True)
        if hasattr(descriptor, 'dynamic_typing'):  # Foxy accepts mixed-type overrides as-is.
            descriptor.dynamic_typing = True
        clutter = self.declare_parameter('clutter_removal', True, descriptor).value
        if type(clutter) is not bool and clutter != 'auto':
            raise ValueError('clutter_removal must be true, false or auto')
        p = lambda k: self.get_parameter(k).value   # noqa: E731
        self.pub = self.create_publisher(String, '/operator/status', 10)
        # reliable, like radar_sim: works for every subscriber
        self.cloud_pub = self.create_publisher(PointCloud2, '/radar/points', 10)
        self.frames = 0
        self.points = 0
        self.vel_res = self.frame_period = 0.0
        self.fixed_tag = float(clutter is True)
        self.auto = _AutoClutter() if clutter == 'auto' else None
        self.stopping = threading.Event()
        if self.auto is not None:
            topic = p('motion_topic')
            try:
                from unitree_go.msg import SportModeState
                check_for_type_support(SportModeState)
            except (ImportError, UnsupportedTypeSupport, NoTypeSupportImportedException,
                    AttributeError) as exc:
                text = 'Unitree SportModeState unavailable; auto disabled: %s' % exc
                self.get_logger().error(text)
                self.auto.error = text
            else:
                qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
                self.create_subscription(SportModeState, topic, self.on_motion, qos)
                self.get_logger().info('Auto clutter removal listening on %s' % topic)

        lines = self.read_cfg(p('radar_cfg'), clutter is True)
        if self.auto is not None and not any(line.split()[0] == 'sensorStart' for line in lines):
            raise RuntimeError('Auto clutter removal requires sensorStart in the radar cfg')
        self.cli = serial.Serial(p('cli_port'), 115200, timeout=0.02, write_timeout=0.2)
        try:
            self.data = serial.Serial(p('data_port'), 921600, timeout=0.1)
            try:
                self.configure(lines)
                self.data.reset_input_buffer()
            except (Exception, KeyboardInterrupt):
                self.stop_sensor()
                self.data.close()
                raise
        except (Exception, KeyboardInterrupt):
            self.cli.close()
            raise
        self.thread = threading.Thread(target=self.read_loop, daemon=True)
        self.thread.start()
        self.cli_thread = None
        if self.auto is not None and self.auto.error is None:
            self.cli_thread = threading.Thread(target=self.clutter_loop, daemon=True)
            self.cli_thread.start()
        self.create_timer(1.0, self.publish_status)
        self.create_timer(10.0, self.report)

    def read_cfg(self, path, clutter):
        if not path:
            raise RuntimeError(
                'radar_cfg is not set (path to the .cfg saved from the mmWave Demo Visualizer)')
        lines = []
        command = 'clutterRemoval %d' % clutter
        with open(path) as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith('%'):
                    continue
                if line.split(maxsplit=1)[0] == 'clutterRemoval':
                    line = command
                lines.append(line)
        if command not in lines:
            start = next((i for i, line in enumerate(lines) if line.split()[0] == 'sensorStart'),
                         len(lines))
            lines.insert(start, command)
        self.doppler_resolution(lines)
        self.get_logger().info('Radar cfg %s: %d commands, clutter removal %s'
                               % (path, len(lines), 'on' if clutter else 'off'))
        return lines

    def doppler_resolution(self, lines):
        """m/s per Doppler bin, from profileCfg and frameCfg."""
        prof = frame = None
        for line in lines:
            w = line.split()
            if w[0] == 'profileCfg':
                prof = w
            elif w[0] == 'frameCfg':
                frame = w
        if frame is not None:
            self.frame_period = float(frame[5]) * 1e-3
        if prof is None or frame is None:
            return
        start_ghz, idle_us, ramp_us = float(prof[2]), float(prof[3]), float(prof[5])
        n_tx = int(frame[2]) - int(frame[1]) + 1
        loops = int(frame[3])
        n_doppler = 2 ** int(math.ceil(math.log2(max(loops, 1))))
        lam = C / (start_ghz * 1e9)
        self.vel_res = lam / (2.0 * n_doppler * n_tx * (idle_us + ramp_us) * 1e-6)

    def configure(self, lines, *, require_stop=False):
        self.cli.reset_input_buffer()
        for line in lines:
            if self.stopping.is_set():
                return
            command = line.split()[0]
            self.cli.write((line + '\n').encode())
            reply = b''
            pos = 0
            result = None
            end = time.monotonic() + (2.0 if command == 'sensorStart' else CLI_TIMEOUT)
            while not self.stopping.is_set() and time.monotonic() < end and result is None:
                reply += self.cli.read(256)
                while (newline := reply.find(b'\n', pos)) >= 0:
                    result = _cli_result(reply[pos:newline])
                    pos = newline + 1
                    if result is not None:
                        break
            if self.stopping.is_set():
                return
            text = 'CLI "%s" -> %s' % (line, _cli_text(reply))
            required = (command == 'clutterRemoval'
                        or (command == 'sensorStop' and require_stop)
                        or (self.auto is not None
                            and (command == 'sensorStart' or result is None)))
            if required and not result:
                raise RuntimeError(text)
            if command in ('clutterRemoval', 'sensorStart') and result:
                self.get_logger().info(text)
            elif not result:
                level = self.get_logger().error if result is False else self.get_logger().warn
                level(text)
        self.get_logger().info('Radar configured and started')

    def on_motion(self, msg):
        self.auto.motion(msg.velocity[0], msg.velocity[1], msg.yaw_speed, time.monotonic())

    def clutter_loop(self):
        """Only this thread uses the CLI port at runtime, with FIFO replies and bounded reads."""
        auto = self.auto
        pending = deque()
        partial = reply = b''
        try:
            while True:
                auto.wake.clear()
                if self.stopping.is_set():
                    return
                on = auto.command(time.monotonic(), bool(pending))
                if on is not None:
                    line = 'clutterRemoval %d' % on
                    pending.append((on, line, time.monotonic() + CLI_TIMEOUT))
                    self.cli.write((line + '\n').encode())
                if not pending:
                    auto.wake.wait(auto.wait_time(time.monotonic()))
                    continue

                # If motion arrives while enabling, do not wait for Done to send the off command.
                # The CLI executes commands and returns their terminal lines in write order.
                partial += self.cli.read(min(256, self.cli.in_waiting) or 1)
                while pending and b'\n' in partial:
                    part, _, partial = partial.partition(b'\n')
                    reply += part + b'\n'
                    result = _cli_result(part)
                    if result is None:
                        continue
                    target, line, _ = pending.popleft()
                    text = 'CLI "%s" -> %s' % (line, _cli_text(reply))
                    reply = b''
                    if not result:
                        self.clutter_failure(text, rejected=target)
                        return
                    if not pending:
                        auto.acknowledged(target, time.monotonic())
                    self.get_logger().info(text)
                if pending and time.monotonic() >= pending[0][2]:
                    self.clutter_failure('CLI "%s" timed out -> %s' %
                                         (pending[0][1], _cli_text(reply + partial)))
                    return
        except serial.SerialException as exc:
            self.clutter_failure('Radar CLI port error: %s' % exc)

    def clutter_failure(self, text, rejected=None):
        self.get_logger().error('%s; auto disabled' % text)
        self.auto.fail(text, confirmed_off=rejected is True)
        if rejected is True:  # Enabling was rejected; the radar was already off.
            return
        try:
            if rejected is False:
                # The off command was rejected while live. Use the supported stopped CLI path.
                self.configure(('sensorStop', 'clutterRemoval 0', 'sensorStart'),
                               require_stop=True)
                self.auto.acknowledged(False, time.monotonic())
                return
        except (RuntimeError, serial.SerialException) as exc:
            text = '%s; cannot confirm off: %s' % (text, exc)
            self.get_logger().error(text)
            self.auto.fail(text)
        # With uncorrelated/missing replies, do not claim off. Stop the sensor instead.
        self.stop_sensor()

    def read_loop(self):
        buf = b''
        uart_idle_at = -math.inf
        while not self.stopping.is_set() and rclpy.ok():
            try:
                # Timestamp before checking the queue: the CLI thread can acknowledge while
                # this thread is descheduled. A partial frame keeps its original idle bound.
                observed_at = time.monotonic()
                waiting = self.data.in_waiting
                if not waiting and not buf:
                    uart_idle_at = observed_at
                buf += self.data.read(min(4096, waiting) or 1)
            except serial.SerialException as e:
                self.get_logger().error('Data port error: %s' % e)
                return
            while True:
                i = buf.find(MAGIC)
                if i < 0:
                    buf = buf[-7:]
                    break
                buf = buf[i:]
                if len(buf) < 16:
                    break
                total = struct.unpack_from('<I', buf, 12)[0]
                if total < 36 or total > 65536:
                    buf = buf[8:]
                    continue
                if len(buf) < total:
                    break
                self.parse_frame(buf[:total], uart_idle_at)
                buf = buf[total:]

    def parse_frame(self, pkt, uart_idle_at):
        tag = self.fixed_tag
        if self.auto is not None:
            tag = self.auto.frame_tag(uart_idle_at, self.frame_period)
        # header: magic(8) version totalPacketLen platform frameNumber timeCpuCycles numDetectedObj
        # numTLVs
        n_tlv = struct.unpack_from('<I', pkt, 32)[0]
        off = 36
        if n_tlv > 10:   # SDK variants with subFrameNumber in the header (xWR16xx)
            n_tlv = struct.unpack_from('<I', pkt, 36)[0]
            off = 40
        pts = np.empty((0, len(RADAR_FIELDS)), dtype=np.float32)
        for _ in range(n_tlv):
            if off + 8 > len(pkt):
                break
            ttype, tlen = struct.unpack_from('<II', pkt, off)
            body = off + 8
            if ttype == TLV_DETECTED_POINTS and body + 4 <= len(pkt):
                n, q = struct.unpack_from('<HH', pkt, body)
                pts = self.parse_points(pkt, body + 4, n, q, tag)
            off = body + tlv_payload(tlen, ttype)
        self.frames += 1
        self.points += len(pts)
        stamp = self.get_clock().now().to_msg()
        self.cloud_pub.publish(make_cloud(pts, stamp, fields=RADAR_FIELDS))

    def parse_points(self, pkt, start, n, q, tag):
        n = min(n, (len(pkt) - start) // 12)
        if n <= 0:
            return np.empty((0, len(RADAR_FIELDS)), dtype=np.float32)
        point = np.dtype([('range', '<u2'), ('doppler', '<i2'), ('peak', '<u2'),
                          ('x', '<i2'), ('y', '<i2'), ('z', '<i2')])
        raw = np.frombuffer(pkt, dtype=point, count=n, offset=start)
        scale = 1.0 / (1 << q)
        out = np.empty((n, len(RADAR_FIELDS)), dtype=np.float32)
        out[:, 0] = raw['y'] * scale          # forward
        out[:, 1] = -raw['x'] * scale         # left
        out[:, 2] = raw['z'] * scale          # up
        out[:, 3] = 10.0 * np.log10(raw['peak'].astype(np.float32) + 1.0)
        out[:, 4] = raw['doppler'] * self.vel_res
        out[:, 5] = tag
        return out

    def publish_status(self):
        if self.auto is None:
            tag, reason, error = self.fixed_tag, 'manual', None
        else:
            tag, reason, error = self.auto.status(time.monotonic())
        mode = {0.0: 'off', 0.5: 'switching', 1.0: 'on'}[tag]
        status = dict(robot='TI AWR1443', clutter_removal=mode, clutter_removal_reason=reason)
        if error is not None:
            status['clutter_removal_error'] = error
        self.pub.publish(String(data=json.dumps(status)))

    def report(self):
        self.get_logger().info(
            'Radar: %d frames in the last 10 s, %d points' % (self.frames, self.points))
        self.frames = self.points = 0

    def stop_sensor(self):
        try:
            self.cli.write(b'sensorStop\n')
        except serial.SerialException as exc:
            self.get_logger().error('Could not stop radar: %s' % exc)

    def stop(self):
        self.stopping.set()
        if self.cli_thread is not None:
            self.auto.wake.set()
            self.cli_thread.join()
        self.thread.join()
        self.stop_sensor()
        self.cli.close()
        self.data.close()


def tlv_payload(tlen, ttype):
    """SDK 2.x reports the TLV payload length without the 8-byte TLV header."""
    return tlen


def main():
    rclpy.init()
    node = RadarDriver()
    spin(node, cleanup=node.stop)


if __name__ == '__main__':
    main()
