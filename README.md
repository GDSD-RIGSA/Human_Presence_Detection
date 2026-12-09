# Human Presence Detection

Human presence detection with a TI AWR1443 mmWave radar mounted on a Unitree B2.
ROS 2 Humble, Ubuntu 22.04. The repo root is a colcon workspace.

## Layout

- `src/rigsa_alpha` – radar driver, detector and tracker, event log, operator panel, simulation, launch files
- `src/b2_radar` – B2 bridge, bag playback, live pose relay for the real robot
- `bags/` – recorded radar bags used by tests and the bag demo
- `scripts/` – demo launchers, bag recording, Docker test runner
- `docs/` – radar message format, startup check, real B2 setup, moving-radar simulation,
  radar pose replay
- `hardware/` – radar mount requirements, CAD and STL files for the radar mount and case

## Setup

```bash
sudo apt install ros-humble-desktop ros-humble-python-qt-binding \
  python3-numpy python3-scipy python3-serial python3-psycopg2
pip install mujoco==3.17.0   # only for the MuJoCo simulation
```

PostgreSQL is optional. Without it the event log uses SQLite.

## Build

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-select b2_radar rigsa_alpha
source install/setup.bash
```

## Test

```bash
colcon test --packages-select b2_radar rigsa_alpha --event-handlers console_direct+
colcon test-result --verbose
```

Or without a local ROS install: `./scripts/docker_test.sh`.
CI runs the same tests on every push (`.github/workflows/tests.yml`).

## Run

Recorded radar bag (no robot or radar needed):

```bash
ros2 launch rigsa_alpha alpha.launch.py robot:=none radar:=bag \
  bag:="$PWD/bags/s7_four" \
  detector_params:="$PWD/src/rigsa_alpha/params/room_improved.yaml" \
  rviz:=false panel:=true event_log:=true
```

Simulated B2 patrol with simulated radar:

```bash
ros2 launch rigsa_alpha alpha.launch.py robot:=scripted radar:=sim \
  waypoint_demo:=true panel:=true event_log:=true rviz:=false
```

Use `free_drive:=true` instead of `waypoint_demo:=true` to drive the B2 with W/A/S/D,
and add `radar_gui:=true` to open the MuJoCo viewer. People are detected while driving;
see [docs/moving_radar.md](docs/moving_radar.md) for detection and the obstacle map.

Real radar on the laptop (AWR1443 on USB): `./scripts/run_room_radar.sh`.
The other `scripts/run_*.sh` files start the same demos with preset options.
To compare radar bags recorded at measured poses, see
[docs/radar_pose_replay.md](docs/radar_pose_replay.md).

Real B2: see [docs/real_b2.md](docs/real_b2.md).
