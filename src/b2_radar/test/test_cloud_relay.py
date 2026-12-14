"""Radar cloud relay: frame filter, restamping and argument checks, without a ROS graph."""
from types import SimpleNamespace

import pytest

pytest.importorskip('rclpy')
from b2_radar.cloud_relay import CloudRelay, parse_args  # noqa: E402
from builtin_interfaces.msg import Time  # noqa: E402
from sensor_msgs.msg import PointCloud2, PointField  # noqa: E402


class FakeLogger:
    def __init__(self):
        self.lines = []

    def info(self, text, **kw):
        self.lines.append(('info', text))

    def warn(self, text, **kw):
        self.lines.append(('warn', text))


class FakeNode:
    def __init__(self, now_ns=0):
        self.logger = FakeLogger()
        self.published = []
        self.subscribed = []
        self.now_ns = now_ns

    def get_logger(self):
        return self.logger

    def get_clock(self):
        node = self
        return SimpleNamespace(now=lambda: SimpleNamespace(
            to_msg=lambda: Time(sec=node.now_ns // 10**9, nanosec=node.now_ns % 10**9)))

    def create_publisher(self, msg_type, topic, qos):
        return SimpleNamespace(publish=self.published.append, topic=topic)

    def create_subscription(self, msg_type, topic, callback, qos):
        self.subscribed.append((topic, callback))


def cloud(frame='radar_link', sec=100):
    msg = PointCloud2()
    msg.header.frame_id = frame
    msg.header.stamp = Time(sec=sec)
    return msg


def make(restamp=True, now_ns=5_000_000_123):
    src, dst = FakeNode(), FakeNode(now_ns)
    relay = CloudRelay(src, dst, '/radar/live_points', restamp=restamp)
    return relay, src, dst


def test_subscribes_on_source_and_publishes_on_destination_only():
    relay, src, dst = make()
    assert [t for t, _ in src.subscribed] == ['/radar/live_points']
    assert dst.subscribed == []
    relay.on_cloud(cloud())
    assert len(dst.published) == 1 and src.published == []


def test_restamps_with_receive_time_by_default():
    relay, src, dst = make(now_ns=5_000_000_123)
    relay.on_cloud(cloud(sec=100))
    stamp = dst.published[0].header.stamp
    assert (stamp.sec, stamp.nanosec) == (5, 123)


def test_restamping_preserves_the_clutter_field_and_payload():
    relay, _, dst = make()
    msg = cloud()
    names = ('x', 'y', 'z', 'intensity', 'velocity', 'clutter_removal')
    msg.fields = [PointField(name=name, offset=4 * k, datatype=PointField.FLOAT32, count=1)
                  for k, name in enumerate(names)]
    msg.height, msg.width, msg.point_step, msg.row_step = 1, 1, 24, 24
    payload = b'\x00' * 20 + b'\x00\x00\x00\x3f'   # transition tag 0.5
    msg.data = payload
    relay.on_cloud(msg)
    [out] = dst.published
    assert out.fields[-1].name == 'clutter_removal' and out.fields[-1].offset == 20
    assert out.point_step == 24 and bytes(out.data) == payload


def test_keep_stamp():
    relay, src, dst = make(restamp=False)
    relay.on_cloud(cloud(sec=100))
    assert dst.published[0].header.stamp.sec == 100


def test_drops_other_frames():
    relay, src, dst = make()
    relay.on_cloud(cloud(frame='base_link'))
    assert dst.published == [] and relay.dropped == 1
    assert any(kind == 'warn' for kind, _ in src.logger.lines)


def test_args():
    a = parse_args(['--from-domain', '42', '--to-domain', '7'])
    assert (a.from_domain, a.to_domain, a.topic) == (42, 7, '/radar/live_points')
    assert not a.keep_stamp
    with pytest.raises(SystemExit):
        parse_args(['--from-domain', '7', '--to-domain', '7'])
    with pytest.raises(SystemExit):
        parse_args(['--from-domain', '300', '--to-domain', '7'])
