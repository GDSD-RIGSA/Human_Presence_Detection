import json
import os
from datetime import datetime

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from rigsa_alpha.common import spin
from rigsa_alpha.event_store import DEFAULT_DSN, DEFAULT_SQLITE, BufferedWriter, EventStore
from rigsa_alpha.track_paths import PathRecorder

UNSAVED_PATH = os.path.expanduser('~/.ros/rigsa_unsaved_events.jsonl')


class EventLogger(Node):
    def __init__(self):
        super().__init__('rigsa_event_logger')
        self.declare_parameter('db_dsn', DEFAULT_DSN)
        self.declare_parameter('sqlite_fallback', True)
        self.declare_parameter('sqlite_path', DEFAULT_SQLITE)
        self.declare_parameter('source', 'sim')
        self.declare_parameter('max_pending', 1000)
        self.declare_parameter('retry_s', 5.0)
        p = self.get_parameter
        self.store = EventStore(p('db_dsn').value, p('sqlite_path').value,
                                fallback=p('sqlite_fallback').value)
        if self.store.backend == 'postgres':
            self.get_logger().info('Event log: PostgreSQL %s' % self.store.where)
        else:
            self.get_logger().warn('PostgreSQL not reachable (%s). Event log falls back to '
                                   'SQLite %s' % (self.store.error, self.store.where))
        self.source = p('source').value
        run_id = self.store.start_run(self.source)
        self.get_logger().info('Patrol run %d started' % run_id)
        self.writer = BufferedWriter(self.store, run_id, max_pending=p('max_pending').value,
                                     retry_s=p('retry_s').value)
        self.recorder = PathRecorder()
        self.run_error = None
        self.create_subscription(String, '/alerts', self.on_alert, 10)
        self.create_subscription(String, '/alerts/ack', self.on_ack, 10)
        self.create_subscription(String, '/tracks', self.on_tracks, 10)
        self.create_subscription(String, '/event_log/new_run', self.on_new_run, 10)
        self.status_pub = self.create_publisher(String, '/event_log/status', 10)
        self.create_timer(1.0, self.publish_status)

    def log(self, lines):
        # One call site per severity: rclpy raises "Logger severity cannot be changed between
        # calls" when the same line logs at different levels, which killed the logger.
        logger = self.get_logger()
        for level, text in lines:
            if level == 'error':
                logger.error(text)
            elif level in ('warn', 'warning'):
                logger.warn(text)
            else:
                logger.info(text)

    def on_alert(self, msg):
        try:
            a = json.loads(msg.data)
        except ValueError as e:
            self.get_logger().error('Rejected alert: not JSON (%s)' % e)
            return
        self.log(self.writer.submit_alert(a))
        self.begin_path(a)

    def begin_path(self, a):
        # The person's path is stored from their alert on; the alert carries where they were.
        try:
            self.recorder.begin(int(a['event']), float(a['x']), float(a['y']),
                                datetime.fromisoformat(a['stamp']).timestamp(),
                                [(float(x), float(y)) for x, y in a.get('trail', ())],
                                float(a.get('age_s', 0.0)))
        except (KeyError, TypeError, ValueError):
            pass     # an alert without a position or time has no path to follow

    def on_tracks(self, msg):
        try:
            data = json.loads(msg.data)
            self.recorder.update([(int(t['event']), float(t['x']), float(t['y']))
                                  for t in data['tracks'] if t.get('event') is not None],
                                 float(data['stamp']))
        except (KeyError, TypeError, ValueError):
            pass     # not a /tracks message this logger can use

    def on_new_run(self, msg):
        logs, run = self.writer.new_run(self.source)
        self.log(logs)
        self.run_error = None if run is not None else logs[-1][1]
        if run is not None:
            self.recorder.clear()
        self.publish_status()
        self.run_error = None     # the refusal is reported once

    def on_ack(self, msg):
        try:
            d = json.loads(msg.data)
        except ValueError as e:
            self.get_logger().error('Rejected operator action: not JSON (%s)' % e)
            return
        self.log(self.writer.submit_action(d))

    def publish_status(self):
        w = self.writer
        self.log(w.flush())
        self.log(w.submit_paths(self.recorder.take_dirty()))
        self.recorder.prune()
        counts = {}
        if w.db_ok:
            try:
                counts = self.store.counts(w.run_id)
            except Exception as e:
                self.get_logger().warn('Event log status query failed: %s' % e,
                                       throttle_duration_sec=10.0)
        self.status_pub.publish(String(data=json.dumps(dict(
            backend=self.store.backend, where=self.store.where, ok=w.db_ok, run=w.run_id,
            counts=counts, pending=len(w.pending), stored=w.stored, rejected=w.rejected,
            dropped=w.dropped, error=w.last_error, run_error=self.run_error))))

    def close(self):
        try:
            self.log(self.writer.flush(force=True))
            self.log(self.writer.submit_paths(self.recorder.take_dirty()))
            self.log(self.writer.flush_paths(force=True))
        except Exception:
            pass
        n = self.writer.dump_pending(UNSAVED_PATH)
        if n:
            print('[event_logger] %d event(s) never reached the database; saved to %s'
                  % (n, UNSAVED_PATH), flush=True)
        try:
            self.store.end_run(self.writer.run_id)
        except Exception:
            pass
        self.store.close()


def main():
    rclpy.init()
    node = EventLogger()
    spin(node, node.close)


if __name__ == '__main__':
    main()
