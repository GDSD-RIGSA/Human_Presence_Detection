#!/usr/bin/env python3
"""Mark what really happens during a recording, so tools/replay_walk.py can score the detector.

Run it on the operator machine (scripts/b2_session.sh runs it in the background and feeds it
`b2_session.sh mark <line>`), in the same environment as real_b2.launch.py, next to

    ros2 bag record -o ~/rigsa_bags/<scene> /radar/live_points /tf /tf_static /alerts /scene_mark

and type a line, then Enter, the moment something happens:

    0 1 2 ...    "people N": from now on N people are in the radar's view (0 = nobody)
    s X Y        "spot X Y": the person now stands on the floor mark X m ahead of and Y m left
                 of where the B2 started; it ends at the next mark (type the people count again
                 when they walk off)
    any text     a note, e.g. "chair", "crossing", "B2 turns"
    q            quit

Each mark goes on /scene_mark as JSON {"t": unix time of the Enter, "label": ...}, so the
replay places it at the right moment even if the recorder joined late, and is appended to
~/rigsa_bags/scene_marks.log as a backup (copy lost marks into the bag's truth.yaml).
Publishes nothing else; never touches the robot.
"""
import argparse
import json
import os
import sys
import time

TOPIC = '/scene_mark'


def label_of(line):
    """Mark label for a typed line; None for an empty line."""
    words = line.split()
    if not words:
        return None
    if len(words) == 1 and words[0].isdigit():
        return f'people {int(words[0])}'
    if words[0] in ('s', 'spot') and len(words) == 3:
        try:
            return 'spot %g %g' % (float(words[1]), float(words[2]))
        except ValueError:
            pass
    return ' '.join(words)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--log', default=os.path.expanduser('~/rigsa_bags/scene_marks.log'))
    a = ap.parse_args()
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String
    rclpy.init()
    node = rclpy.create_node('scene_mark')
    # transient local: a recorder started after a mark still gets it (the replay drops marks
    # from before its recording by their time)
    pub = node.create_publisher(String, TOPIC, QoSProfile(
        depth=100, reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL))
    os.makedirs(os.path.dirname(a.log) or '.', exist_ok=True)
    print(f'Marking on {TOPIC} (domain {os.environ.get("ROS_DOMAIN_ID", "0")}); '
          f'0-9 people in view, "s X Y" floor mark, text = note, q = quit')
    try:
        with open(a.log, 'a') as log:
            for line in sys.stdin:
                now = time.time()
                if line.strip() == 'q':
                    break
                label = label_of(line)
                if label is None:
                    continue
                data = json.dumps(dict(t=round(now, 3), label=label))
                pub.publish(String(data=data))
                log.write(data + '\n')
                log.flush()
                print(time.strftime('%H:%M:%S', time.localtime(now)) + f'  {label}')
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
