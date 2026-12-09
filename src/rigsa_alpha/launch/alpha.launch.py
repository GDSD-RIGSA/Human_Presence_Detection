"""RIGSA alpha demo: B2 + radar sim, person detector, event log (PostgreSQL), RViz2, panel.

  robot:=unitree   (default) the B2 in unitree_mujoco, which must already be running:
                   ./unitree_mujoco -r b2 -s scene_rigsa.xml -i 1 -n lo
                   Run this launch in a terminal with `source ~/unitree_ros2/setup_local.sh`
                   and ROS_DOMAIN_ID=1.
                   Also starts b2_radar's b2_bridge (RIG-47) and b2_sim_control's stand node
                   (stand:=false to skip).
  robot:=scripted  no unitree stack needed: a scripted B2 patrols the hallway
                   (patrol:=false: it stands still at the sentry post, e.g. to film it)
                   (stop_scan:=true with simulated radar: stop briefly to scan, then resume)
  detector_params:=<yaml>  detector overrides, e.g. share/rigsa_alpha/params/room_improved.yaml
                           (room mode)
  robot:=replay    no simulation: play a recorded bag in a second terminal (ros2 bag play <bag>)
  robot:=none      room test with the real TI AWR1443 on a stand (no robot):
                   radar_cfg:=<.cfg from the TI visualizer>, radar_height:=1.0,
                   cli_port:=/dev/ttyACM0, data_port:=/dev/ttyACM1. No evaluator (no ground truth).
                   bag:=<rosbag2 folder> selects radar:=bag when radar is auto.

radar:=auto (default: real for robot:=none, sim otherwise), sim, real (the TI AWR1443 over USB,
same options as robot:=none) or bag (bag:=<rosbag2 folder with /radar/points>, bag_loop:=true).
With robot:=unitree or scripted, radar:=real / bag put the recorded or live radar on the B2's nose.
view:=2d (default, top-down) or 3d (orbit camera behind the B2).
wall_mask:=auto (default: the map's walls hide points only with the simulated radar), true, false.
For radar:=sim, radar_x/y/z (metres) and radar_roll/pitch/yaw (degrees) set the mount in base_link.
Stop-and-scan applies only to a scripted patrol with a simulated radar.

event_log / panel: auto (default) starts the event logger and operator panel only when the event
log (rigsa_alpha.event_store) is installed; true / false to force.
Other options: radar_gui:=true (MuJoCo window of the radar world: building, people, B2),
rviz:=false, panel:=false, evaluate:=false, operator:=<name>, seed:=<n>,
b2_xml:=<path to unitree_robots/b2/b2.xml>,
db_dsn:="host=localhost port=5432 dbname=rigsa user=rigsa password=rigsa"
"""
import math
import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch_ros.actions import Node

from rigsa_alpha.common import rpy_quat
from rigsa_alpha.scenario import SENTRY_POST, SIM_PERSON_SNR_DB, TOP_RADAR_XYZ

try:
    from rigsa_alpha.event_store import DEFAULT_DSN
    HAVE_EVENT_LOG = True
except ImportError:   # event log (RIG-56..59) not installed: run the detector without it
    DEFAULT_DSN = 'host=localhost port=5432 dbname=rigsa user=rigsa password=rigsa'
    HAVE_EVENT_LOG = False


# Real radar points are sparser and jumpier than simulated ones (clutter removal, ~15 deg
# azimuth): keep tracks through longer gaps and give the same ID back to a person who reappears
# nearby.
ROOM_TRACKING = {'gate': 2.0, 'lost_after': 4.0, 'reacquire_s': 15.0, 'reacquire_m': 3.0,
                 'eps': 0.6}


RVIZ = {'2d': 'operator.rviz', '3d': 'demo.rviz'}
RADAR_MOUNT_ARGS = dict(zip(('radar_x', 'radar_y', 'radar_z', 'radar_roll', 'radar_pitch',
                            'radar_yaw'), (*TOP_RADAR_XYZ, 0.0, 0.0, 0.0)))


def b2_urdf():
    try:
        path = os.path.join(get_package_share_directory('b2_description'), 'urdf',
                            'b2_description.urdf')
    except PackageNotFoundError:
        return None
    with open(path) as f:
        return f.read()


def setup(context):
    a = {k: v for k, v in context.launch_configurations.items()}

    def on(k):
        return a[k].lower() in ('true', '1', 'yes') or (a[k] == 'auto' and HAVE_EVENT_LOG)
    robot = a['robot']
    if robot not in ('unitree', 'scripted', 'replay', 'none'):
        raise RuntimeError(
            "robot must be 'unitree', 'scripted', 'replay' or 'none', not %r" % robot)
    room = robot == 'none'
    radar = a['radar']
    if radar == 'auto':
        radar = ('bag' if a['bag'] else 'real') if room else 'sim'
    if radar not in ('sim', 'real', 'bag'):
        raise RuntimeError("radar must be 'auto', 'sim', 'real' or 'bag', not %r" % radar)
    if radar == 'sim' and room:
        raise RuntimeError('robot:=none needs radar:=real or radar:=bag')
    if radar == 'sim' and robot == 'replay':
        radar = 'none'
    share = get_package_share_directory('rigsa_alpha')
    urdf = None if room else b2_urdf()
    mount = {}
    if radar == 'sim':
        x, y, z, roll, pitch, yaw = (float(a[k]) for k in RADAR_MOUNT_ARGS)
        mount['radar_mount'] = [x, y, z, *rpy_quat(*map(math.radians, (roll, pitch, yaw)))]
    stop_scan = robot == 'scripted' and radar == 'sim' and on('patrol') and on('stop_scan')
    waypoint_demo = on('waypoint_demo')
    free_drive = on('free_drive')
    if (waypoint_demo or free_drive) and not stop_scan:
        raise RuntimeError('route demos require robot:=scripted radar:=sim patrol:=true '
                           'stop_scan:=true')
    if waypoint_demo and free_drive:
        raise RuntimeError('choose either waypoint_demo or free_drive')
    manual_scan = free_drive or on('manual_scan')
    if manual_scan and not (waypoint_demo or free_drive):
        raise RuntimeError('manual_scan requires waypoint_demo:=true or free_drive:=true')
    actions = [Node(package='rigsa_alpha', executable='site', output='screen',
                    parameters=[{'robot_box': urdf is None and not room, 'room': room,
                                 'radar_height': float(a['radar_height']),
                                 'waypoint_demo': waypoint_demo, 'free_drive': free_drive,
                                 **mount}])]
    if radar == 'real':
        actions.append(Node(package='rigsa_alpha', executable='radar_driver', output='screen',
                            parameters=[{'radar_cfg': os.path.expanduser(a['radar_cfg']),
                                         'cli_port': a['cli_port'],
                                         'data_port': a['data_port']}]))
    elif radar == 'bag':
        actions.append(Node(package='b2_radar', executable='bag_radar', output='screen',
                            parameters=[{'bag': os.path.expanduser(a['bag']),
                                         'loop': on('bag_loop')}]))
    if urdf is None and not room:
        actions.append(LogInfo(
            msg='b2_description not found: RViz shows a box instead of the B2 model'))
    elif not room:
        actions.append(Node(package='robot_state_publisher', executable='robot_state_publisher',
                            output='log',
                            parameters=[{'robot_description': urdf}]))
    if robot == 'unitree':
        actions.append(Node(package='b2_radar', executable='b2_bridge', output='screen',
                            parameters=[{'post': [float(v) for v in SENTRY_POST]}]))
        if on('stand'):
            actions.append(Node(package='b2_sim_control', executable='stand',
                                output='screen'))
    elif robot == 'scripted':
        actions.append(Node(package='rigsa_alpha', executable='scripted_robot',
                            output='screen', parameters=[{'patrol': on('patrol'),
                                                          'stop_scan': stop_scan,
                                                          'waypoint_demo': waypoint_demo,
                                                          'free_drive': free_drive,
                                                          'manual_scan': manual_scan}]))
    if robot in ('unitree', 'scripted') and radar == 'sim':
        actions.append(Node(package='rigsa_alpha', executable='radar_sim', output='screen',
                            parameters=[{'gui': on('radar_gui'),
                                         'b2_xml': os.path.expanduser(a['b2_xml']),
                                         'seed': int(a['seed']), 'stop_scan': stop_scan,
                                         'waypoint_demo': waypoint_demo,
                                         'free_drive': free_drive,
                                         'manual_scan': manual_scan,
                                         **mount}]))
    actions += [
        Node(package='rigsa_alpha', executable='detector', output='screen',
             parameters=([ROOM_TRACKING] if radar in ('real', 'bag') else [])
             + ([{'snr_db': SIM_PERSON_SNR_DB}] if free_drive and radar == 'sim' else [])
             + ([os.path.expanduser(a['detector_params'])] if a['detector_params'] else [])
             + [{'room': room, 'wall_mask': a['wall_mask'] == 'true' or (
                 a['wall_mask'] == 'auto' and radar in ('sim', 'none'))}]),
    ]
    if on('event_log'):
        actions.append(Node(package='rigsa_alpha', executable='event_logger', output='screen',
                            parameters=[{'db_dsn': a['db_dsn'],
                                         'source': radar if radar in ('real', 'bag') else robot}]))
    if on('evaluate') and radar in ('sim', 'none'):
        actions.append(Node(package='rigsa_alpha', executable='evaluator',
                            output='screen'))
    if on('panel'):
        actions.append(Node(package='rigsa_alpha', executable='operator_panel', output='screen',
                            parameters=[{'db_dsn': a['db_dsn'], 'operator': a['operator']}]))
    if on('rviz'):
        actions.append(Node(package='rviz2', executable='rviz2', output='log',
                            arguments=['-d', os.path.join(share, 'rviz', RVIZ[a['view']])]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robot', default_value='unitree',
                              description="'unitree', 'scripted' or 'replay'"),
        DeclareLaunchArgument('stand', default_value='true',
                              description='robot:=unitree: start b2_sim_control stand'),
        DeclareLaunchArgument('patrol', default_value='true',
                              description='robot:=scripted: false = stand still at the '
                                          'sentry post'),
        DeclareLaunchArgument('stop_scan', default_value='true',
                              description='stop-and-scan cadence for scripted radar simulation'),
        DeclareLaunchArgument('waypoint_demo', default_value='false',
                              description='one-shot L-shaped scripted stop-and-scan route'),
        DeclareLaunchArgument('free_drive', default_value='false',
                              description='drive and choose scan stops in a larger arena'),
        DeclareLaunchArgument('manual_scan', default_value='false',
                              description='wait for operator Scan at each waypoint'),
        DeclareLaunchArgument('b2_xml', default_value='~/unitree_mujoco/unitree_robots/b2/b2.xml'),
        DeclareLaunchArgument('radar_gui', default_value='false',
                              description='MuJoCo window of the radar world'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('panel', default_value='auto',
                              description='operator alerts panel '
                                          '(auto: on when the event log is installed)'),
        DeclareLaunchArgument('event_log', default_value='auto',
                              description='event_logger node '
                                          '(auto: on when the event log is installed)'),
        DeclareLaunchArgument('evaluate', default_value='true',
                              description='score detections against ground truth'),
        DeclareLaunchArgument('db_dsn', default_value=DEFAULT_DSN),
        DeclareLaunchArgument('operator', default_value='operator'),
        DeclareLaunchArgument('seed', default_value='-1'),
        DeclareLaunchArgument('radar_cfg', default_value='',
                              description='robot:=none: .cfg for the real radar'),
        DeclareLaunchArgument('radar_height', default_value='1.0',
                              description='robot:=none: radar height, m'),
        *(DeclareLaunchArgument(key, default_value=str(value)) for key, value in
          RADAR_MOUNT_ARGS.items()),
        DeclareLaunchArgument('cli_port', default_value='/dev/ttyACM0'),
        DeclareLaunchArgument('data_port', default_value='/dev/ttyACM1'),
        DeclareLaunchArgument('radar', default_value='auto',
                              description="'auto', 'sim', 'real' or 'bag'"),
        DeclareLaunchArgument('bag', default_value='',
                              description='rosbag2 folder for radar:=bag or robot:=none'),
        DeclareLaunchArgument('bag_loop', default_value='true'),
        DeclareLaunchArgument('view', default_value='2d', description="'2d' or '3d' RViz view"),
        DeclareLaunchArgument('wall_mask', default_value='auto',
                              description="drop points on the map's walls: auto (only for the "
                                          'simulated radar), true or false'),
        DeclareLaunchArgument('detector_params', default_value='',
                              description='yaml with detector overrides, '
                                          'e.g. params/room_improved.yaml'),
        OpaqueFunction(function=setup),
    ])
