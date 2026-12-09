# Real B2: Foxy telemetry, Humble operator

`pc4` (Ubuntu 20.04 / Foxy) publishes TI radar clouds and relays Unitree
odometry to the Humble laptop. The laptop does not join the Unitree domain.
Move the B2 with its dedicated remote. Do not start the simulation bridge,
stand node, or full robot launch.

## 1. Set up the field network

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

## 2. Run acquisition and the read-only pose tap on `pc4`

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

## 3. Verify and run the operator panel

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
- **Obstacle map:** orange cells mark repeated radar returns placed with the
  pose at each frame. Unmarked space is unknown; see
  [moving_radar.md](moving_radar.md#obstacle-map).
- **Scan once:** forwards timestamp-aligned clouds to `/radar/points` for up
  to six seconds. **Stop scan** cancels capture.
- **Scan while parked:** available after one second within 5 cm and 5° of the
  settling pose. Capture ends on **Stop scan**, movement beyond those
  limits, or stale data.

Scan controls neither stop the radar hardware nor command robot movement.
To shut down, press **Ctrl+C** on `pc4` and confirm the radar stopped onsite.
Stop the pose pipe and laptop processes separately.
