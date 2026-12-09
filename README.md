# Human_Presence_Detection
Using mmWave Radar in Unitree B2, we aim to develop a mobile human presence detection platform.

# Testing

## Docker (no ROS 2 install needed)

`scripts/docker_test.sh` builds `docker/Dockerfile` (ROS 2 Humble), starts a throwaway PostgreSQL 14 on a private network, then runs `colcon build` and `colcon test` for `b2_radar` and `rigsa_alpha`. Run it from bash or WSL:

```bash
./scripts/docker_test.sh                                  # about 1 min with a cached image
./scripts/docker_test.sh --packages-select rigsa_alpha    # extra arguments go to colcon test
```

The repo is mounted read-only and built in a container-local copy, so no `build/`, `install/` or `log/` appears in the tree. The image has pytest, numpy, scipy, psycopg2, pyserial, rosbag2, Qt (`python_qt_binding`, used offscreen) and MuJoCo `3.17.0`.

If the script fails with `cannot execute: required file not found`, the checkout has CRLF line endings (Windows with `core.autocrlf=true`). `.gitattributes` forces LF for `*.sh`; re-checkout the file with `git rm --cached scripts/docker_test.sh && git checkout -- scripts/docker_test.sh`.

## Ubuntu 22.04 with ROS 2 Humble

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-select b2_radar rigsa_alpha
source install/setup.bash
colcon test --packages-select b2_radar rigsa_alpha --event-handlers console_direct+
colcon test-result --verbose
```

The MuJoCo and Qt tests require `mujoco` and `python_qt_binding`.

## Continuous integration

`.github/workflows/tests.yml` runs `ament_flake8 src` and the colcon test suite with PostgreSQL 14.

## Scripted B2: stop and scan

With the workspace built and sourced, run the simulated patrol with the MuJoCo viewer:

```bash
ros2 launch rigsa_alpha alpha.launch.py robot:=scripted radar:=sim \
  radar_gui:=true rviz:=false panel:=false event_log:=false
```

The B2 walks 2 m, settles for 0.5 s, scans for 3 s, and moves again.
`/radar/points` is silent while walking, settling, or turning. The launch log
shows the patrol phase. Use `stop_scan:=false` for the continuous-scanning
patrol or `patrol:=false` for the stationary sentry mode. This is a scripted
simulation, not a motion interlock for the physical B2.

The green radar box above the LiDAR is a visual placeholder. The mount can be
repositioned by relaunching with `radar_x/y/z` (metres) and
`radar_roll/pitch/yaw` (degrees), all relative to `base_link`. For example,
append `radar_z:=0.34 radar_yaw:=18.0`. The box, RViz marker and scan rays use
the same mount pose. The stock viewer does not edit that fixed mount by dragging.

### L-shaped waypoint demo

```bash
ros2 launch rigsa_alpha alpha.launch.py robot:=scripted radar:=sim \
  waypoint_demo:=true seed:=17 panel:=true event_log:=true rviz:=false
```

The B2 travels 4 m north, settles and scans, then turns left and travels
2 m west to the second scan stop. The run ends parked at the second stop.
The panel opens the **Waypoint map** tab: planned route, pose-derived trail,
scan stops, and saved alert positions on a local grid. Select an event to
highlight the B2's pose and the estimated person location at detection time.
Add `radar_gui:=true` to watch the same route in MuJoCo.

Add `manual_scan:=true` to test operator-triggered scanning. **Waypoint map**
opens maximized with a wider map pane and the alert history alongside it.
At each settled waypoint, **Scan once** runs for three seconds, while
**Scan while parked** streams until **Stop scan** is pressed. Start controls
are disabled during movement, settling, or scanning, and when robot status is
stale. After scanning ends the scripted B2 continues or parks at the final
stop. These controls are simulation-only, not a physical radar interlock.

### Free-drive arena

```bash
ros2 launch rigsa_alpha alpha.launch.py robot:=scripted radar:=sim \
  free_drive:=true seed:=17 panel:=true event_log:=true rviz:=false
```

In the 40 m × 32 m **Arena map**, click the map and hold **W/S** to drive
forward/back or **A/D** to turn (arrow keys also work). Release to stop.
Wheel zooms, drag pans, **Arena overview** fits the arena, and **Follow B2**
recenters it. People detection runs while driving and while parked, without
pressing Scan. **Scan once** and **Scan while parked** are optional: they
hold the simulated robot and record a scan stop. **Stop scan** releases a
parked scan. The cyan trail, scan stops, and saved alerts use map coordinates.
This keyboard-controlled arena is simulation-only.

## Operator panel from a radar recording

With the workspace built and sourced, run from the repo root on a machine
with a desktop session:

```bash
ros2 launch rigsa_alpha alpha.launch.py robot:=none radar:=bag \
  bag:="$PWD/bags/s7_four" \
  detector_params:="$PWD/src/rigsa_alpha/params/room_improved.yaml" \
  rviz:=false panel:=true event_log:=true
```

No robot, radar, or MuJoCo viewer is needed. The detector generates new alerts
from the recorded clouds; bag playback loops by default. Use `bags/s2_one`
for the single-person recording. The event logger and panel share the same
local event store (PostgreSQL if configured, otherwise SQLite on this host).
In this mode the footer can show active radar input without a robot status
heartbeat. For an acknowledgment check, verify the status in Recent events
and on `/tracks`, not only the color of the current alert.

The operator window includes a radar-relative plot of current tracks. A gold
ring identifies the track associated with the displayed alert. Alert range
and bearing are the values at detection time; the plot continues to show the
track's current position. Turn on **Show raw radar returns** to inspect returns
separately from tracked people. If radar or track updates stop for three
seconds, the plot marks that feed stale. RViz is optional for debugging.

Select a row in **Recent events** to see the saved robot position and heading,
and the estimated person position, at detection time in the `map` frame.
The newest event is shown when no row is selected. These saved coordinates
remain visible even when live radar data goes stale. Room-bag coordinates
use the local test frame; they are not positions in a surveyed building.
To handle an older detection from the active run, select it in **Recent
events** and check the **Selected event** label before clicking
**Acknowledge** or **False alarm**. **Use latest alert** clears the selection.

## Real B2: Foxy telemetry, Humble operator

`pc4` (Ubuntu 20.04 / Foxy) publishes TI radar clouds and relays Unitree
odometry to the Humble laptop. The laptop does not join the Unitree domain.
Move the B2 with its dedicated remote. Do not start the simulation bridge,
stand node, or full robot launch.

### 1. Set up the field network

Synchronize both clocks. Use wired LAN IPv4 addresses, or Tailscale IPv4
addresses on both hosts. In each field terminal, source the local ROS distro
and run from the repo root. Use the same unused domain on both hosts, separate
from the Unitree domain.

```bash
read -rp 'Other machine IPv4 (wired LAN or Tailscale): ' PEER_IP
source scripts/rigsa_field_dds.sh "$PEER_IP" 42
```

Check the printed route. Allow bidirectional Fast DDS UDP between the field
addresses (domain 42 starts at UDP 17900). Keep the operator laptop off the
robot control network; ROS domains do not enforce access control.

### 2. Run acquisition and the read-only pose tap on `pc4`

Park the B2 and check the radar mount and cables. Verify the XDS110 serial
IDs with `ls -l /dev/serial/by-id/`. Run in a Foxy field terminal:

```bash
export PYTHONPATH="$PWD/src/rigsa_alpha:$HOME/.local/rigsa-foxy-deps${PYTHONPATH:+:$PYTHONPATH}"
xds=/dev/serial/by-id/usb-Texas_Instruments_XDS110__02.03.00.14__Embed_with_CMSIS-DAP_R1021040
profile="$PWD/src/rigsa_alpha/radar_cfg/profile_test.cfg"
test -r "$profile" &&
  test -r "${xds}-if00" && test -w "${xds}-if00" &&
  test -r "${xds}-if03" && test -w "${xds}-if03" &&
  PYTHONDONTWRITEBYTECODE=1 python3 -m rigsa_alpha.radar_driver_node --ros-args \
    -p clutter_removal:=false \
    -p radar_cfg:="$profile" -p cli_port:="${xds}-if00" -p data_port:="${xds}-if03" \
    -r /radar/points:=/radar/live_points
```

Requires NumPy and pyserial; no colcon build on `pc4`. Clutter removal is off
so stationary targets can appear in the alignment check.

In the native Unitree ROS environment on `pc4`, verify that `/sportmodestate`
or `/lf/sportmodestate` delivers `unitree_go/msg/SportModeState` with `position`
and `imu_state.quaternion`. Without live odometry, test radar delivery only.

Run the pipe from a fresh terminal on `pc4`. Source the native Unitree setup
only in the tap subshell:

```bash
read -rp 'Path to the native Unitree ROS 2 setup script on pc4: ' UNITREE_SETUP
read -rp 'Confirmed SportModeState topic: ' STATE_TOPIC
read -rp 'Humble operator IPv4: ' PEER_IP
set -o pipefail
(
  source "$UNITREE_SETUP" >&2 &&
    export PYTHONPATH="$PWD/src/b2_radar${PYTHONPATH:+:$PYTHONPATH}" &&
    exec python3 -m b2_radar.b2_live_pose tap --ros-args -p state_topic:="$STATE_TOPIC"
) | (
  source /opt/ros/foxy/setup.bash &&
    source scripts/rigsa_field_dds.sh "$PEER_IP" 42 &&
    export PYTHONPATH="$PWD/src/b2_radar${PYTHONPATH:+:$PYTHONPATH}" &&
    exec python3 -m b2_radar.b2_live_pose relay
)
```

### 3. Verify and run the operator panel

Build the Humble workspace with `ros-humble-python-qt-binding` installed.
Source Humble, the workspace overlay, and the field DDS helper in each
operator terminal. Check for nonempty `radar_link` clouds on
`/radar/live_points` and fresh odometry with
`ros2 run tf2_ros tf2_echo map base_link`.

In a separate operator terminal, publish the measured radar mount. Enter
translation from `base_link` in metres and orientation in radians.

```bash
read -rp 'Radar mount x y z yaw pitch roll: ' X Y Z YAW PITCH ROLL
ros2 run tf2_ros static_transform_publisher \
  --x "$X" --y "$Y" --z "$Z" --yaw "$YAW" --pitch "$PITCH" --roll "$ROLL" \
  --frame-id base_link --child-frame-id radar_link
```

```bash
ros2 run rigsa_alpha operator_panel --ros-args -p real_b2:=true
```

In **Live B2**, check that the arrow and trail follow a short translation
and turn using the remote. A stationary radar target should stay near the
same point. `map` is local Unitree odometry, not surveyed position.

- **Preview:** `/radar/live_points` streams continuously.
- **Scan once:** forwards timestamp-aligned clouds to `/radar/points` for up
  to six seconds. **Stop scan** cancels capture.
- **Scan while parked:** available after one second within 5 cm and 5° of the
  settling pose. Capture ends on **Stop scan**, movement beyond those
  limits, or stale data.

Scan controls neither stop the radar hardware nor command robot movement.
To shut down, press **Ctrl+C** on `pc4` and confirm the radar stopped onsite.
Stop the pose pipe and laptop processes separately.

## Dashboard obstacle map

In the MuJoCo free-drive arena (`free_drive:=true radar_gui:=true panel:=true`),
open **Arena map**. A short wall ahead and to the right gives the radar a
stationary target. Gold dots are current radar returns; orange squares mark
40 cm cells hit in at least three distinct frames within two seconds. Cells
fade from the map after six seconds without reconfirmation.

The map uses the radar pose at each cloud timestamp and updates while
driving. The people detector masks known arena walls; the obstacle layer
still shows returned wall points and does not use the wall layout.
**Live B2** uses its existing continuous radar preview for the same display.
Unmarked space is unknown; the layer does not classify walls, warn about
collisions, or control motion.

# Software Implementation Tasks
Tasks per Sprint - Current Progress

## Sprint 4
- PB09 - Done and Merged to Dev in PR2
- PB11 - Done
- PB12 - Done
- PB17 - Done

## Sprint 5
- PB08 - Hardware Mounting Bracket - In progress - Jaime
- PB13 - Improvements in Radar to allow more precises multi tracking - To Do - Eduardo, Djordje
