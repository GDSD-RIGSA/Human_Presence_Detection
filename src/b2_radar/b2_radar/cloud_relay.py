"""Copy the real B2 radar cloud from one ROS 2 domain to another, one way (remote read).

  python3 -m b2_radar.cloud_relay --from-domain 42 --to-domain 7 \
      [--topic /radar/live_points] [--keep-stamp]

Used by scripts/run_remote_b2.sh: the local zenoh client bridge delivers RIGSA's allow-listed
topics on a loopback-only domain (42); the operator panel runs on another (7). This relay
subscribes there and republishes on the operator domain. It never publishes on the source domain.

By default the header stamp is replaced with this computer's receive time. The B2 pose (/tf
map -> base_link) is stamped the same way by b2_live_pose, so cloud and pose share one clock and
the same network delay, and pc4's (unsynchronised) clock does not matter. --keep-stamp keeps
pc4's stamps; use it only when both clocks are synchronised. Clouds not in radar_link are
dropped (the panel ignores them).
"""
import argparse
import sys

import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import PointCloud2

from b2_radar.common import RADAR_FRAME


class CloudRelay:
    """Subscribes on `src`, publishes on `dst` (two nodes, usually in different domains)."""

    def __init__(self, src, dst, topic, restamp=True, frame=RADAR_FRAME):
        self.restamp = restamp
        self.frame = frame
        self.clock = dst.get_clock()
        self.log = src.get_logger()
        self.sent = 0
        self.dropped = 0
        self.pub = dst.create_publisher(PointCloud2, topic, qos_profile_sensor_data)
        src.create_subscription(PointCloud2, topic, self.on_cloud, qos_profile_sensor_data)
        kind = 'receive-time' if restamp else 'source'
        self.log.info('Waiting for %s (%s stamps)' % (topic, kind))

    def on_cloud(self, msg):
        if msg.header.frame_id != self.frame:
            self.dropped += 1
            self.log.warn('Dropped cloud in frame %r (expected %r)'
                          % (msg.header.frame_id, self.frame), throttle_duration_sec=5.0)
            return
        if self.restamp:
            msg.header.stamp = self.clock.now().to_msg()
        self.pub.publish(msg)
        self.sent += 1
        if self.sent == 1:
            self.log.info('Relaying radar clouds')


def parse_args(argv):
    p = argparse.ArgumentParser(prog='python3 -m b2_radar.cloud_relay',
                                description=__doc__.split('\n')[0])
    p.add_argument('--from-domain', type=int, required=True)
    p.add_argument('--to-domain', type=int, required=True)
    p.add_argument('--topic', default='/radar/live_points')
    p.add_argument('--keep-stamp', action='store_true',
                   help='keep the source stamps (clocks synchronised)')
    args = p.parse_args(argv)
    for d in (args.from_domain, args.to_domain):
        if not 0 <= d <= 232:
            p.error('domains must be 0-232')
    if args.from_domain == args.to_domain:
        p.error('--from-domain and --to-domain must differ')
    return args


def main(argv=None):
    argv = sys.argv if argv is None else argv
    args = parse_args(remove_ros_args(argv)[1:])
    ctx_src, ctx_dst = Context(), Context()
    rclpy.init(context=ctx_src, domain_id=args.from_domain)
    rclpy.init(context=ctx_dst, domain_id=args.to_domain)
    src = Node('b2_cloud_relay_in', context=ctx_src)
    dst = Node('b2_cloud_relay_out', context=ctx_dst)
    CloudRelay(src, dst, args.topic, restamp=not args.keep_stamp)
    executor = SingleThreadedExecutor(context=ctx_src)
    executor.add_node(src)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    except Exception:
        if ctx_src.ok():              # not a signal-driven shutdown
            raise
    finally:
        executor.shutdown()
        src.destroy_node()
        dst.destroy_node()
        rclpy.try_shutdown(context=ctx_src)
        rclpy.try_shutdown(context=ctx_dst)


if __name__ == '__main__':
    main()
