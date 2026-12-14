"""pose_offset_s can be changed on a running detector (the operator panel's Settings tab)."""
from types import SimpleNamespace

import pytest

rclpy = pytest.importorskip('rclpy')
pytest.importorskip('tf2_ros')
from rclpy.parameter import Parameter  # noqa: E402
from sensor_msgs.msg import PointCloud2  # noqa: E402

from rigsa_alpha.detector_node import POSE_OFFSET_DESCRIPTION, DetectorNode  # noqa: E402


@pytest.fixture
def node(monkeypatch):
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    rclpy.init(args=['--ros-args', '-p', 'wall_mask:=false', '-p', 'pose_offset_s:=-0.06'])
    try:
        detector = DetectorNode()
        try:
            yield detector
        finally:
            detector.destroy_node()
    finally:
        rclpy.shutdown()


def test_parameter_is_declared_as_live_settable(node):
    description, = node.describe_parameters(['pose_offset_s'])
    assert description.description == POSE_OFFSET_DESCRIPTION
    assert not description.read_only


def test_next_cloud_looks_up_the_pose_with_the_new_offset(node):
    lookups, processed = [], []
    identity = SimpleNamespace(transform='pose')
    node.tf_buffer = SimpleNamespace(lookup_transform=lambda target, frame, when: (
        lookups.append(when.nanoseconds), identity)[1])
    node.detector = SimpleNamespace(static_doppler=0)
    node.process = lambda *args, **kwargs: processed.append(args[1].nanoseconds)

    def cloud(sec):
        msg = PointCloud2()
        msg.header.stamp.sec = sec
        msg.header.frame_id = 'radar_link'
        return msg

    node.on_points(cloud(100))
    result, = node.set_parameters([Parameter('pose_offset_s', value=-0.25)])
    assert result.successful
    node.on_points(cloud(101))

    # Each cloud looks up the radar and robot pose at stamp + offset.
    assert lookups == [99_940_000_000] * 2 + [100_750_000_000] * 2
    assert processed == [99_940_000_000, 100_750_000_000]


@pytest.mark.parametrize('value', [float('nan'), float('inf'), 1e300])
def test_non_finite_offsets_are_rejected_and_the_old_one_stays(node, value):
    result, = node.set_parameters([Parameter('pose_offset_s', value=value)])
    assert not result.successful and 'finite' in result.reason
    assert node.get_parameter('pose_offset_s').value == pytest.approx(-0.06)
