# Real B2: Foxy telemetry, Humble operator

`pc4` (Ubuntu 20.04 / Foxy) publishes TI radar clouds and relays Unitree
odometry to the Humble laptop. The laptop does not join the Unitree domain.
Move the B2 with its dedicated remote. Do not start the simulation bridge,
stand node, or full robot launch.

## Remote read through RIGSA

On RIGSA's `pc4` (`.164`), team accounts cannot send UDP to the tailnet or LAN
(`/usr/local/lib/b2/corte.nft`), so the field DDS setup below cannot reach an
off-box operator from there. RIGSA's supported route is *lectura remota*: a
read-only zenoh bridge on `pc4` (`127.0.0.1:30447`) that serves the sensor
mirror's allow-listed topics (domain 42), reached through `ssh -L`. It works
only during a RIGSA access window.

- **Pose:** works today (`rt/sportmodestate`).
- **Radar:** needs RIGSA to add `^rt/radar/live_points$` to the `allow` list
  in `/usr/local/lib/b2/lectura-remota/b2.json5`, and the radar running on
  `pc4` with `scripts/run_pc4_radar.sh`.

Operator (Humble):

```bash
scripts/setup_remote_b2.sh            # once: zenoh-bridge-dds 1.10.2 + unitree_go messages, no sudo
scripts/run_remote_b2.sh --check      # verify map -> base_link for 10 s and report the radar rate
RADAR_MOUNT="x y z yaw pitch roll" scripts/run_remote_b2.sh   # run until Ctrl+C
```

`pc4` (Foxy), from its checkout or without one:

```bash
scripts/run_pc4_radar.sh --check      # mode, DDS, XDS110 ports, profile, deps; starts nothing
scripts/run_pc4_radar.sh              # radar -> /radar/live_points on 42/lo, CycloneDDS; Ctrl+C stops
ssh <pc4> 'bash -s -- --check' < scripts/run_pc4_radar.sh
```

On `pc4` the radar runs with CycloneDDS on 42 over `lo`, next to RIGSA's
mirror; Foxy's Fast DDS on 42 fails there (`bad_alloc`, no discovery). The
script refuses to run unless `~/sdk/entorno.sh` selects the mirror, and writes
its DDS file on each start (`pc4` empties `/run/user/<uid>` at logout). During a
RIGSA in-person (walking) test for this account, `entorno.sh` selects the real
channel (`0 eth0`); `RADAR_ALLOW_IN_TEST=1` lets the radar start anyway, still
only on 42 over `lo`, when RIGSA runs the mirror and lectura remota in that
session.

The operator launcher checks the access window over SSH, opens the tunnel and
runs a local client bridge on a loopback-only domain (42). From there,
`b2_live_pose tap | relay` publishes `/tf` map -> base_link (20 Hz,
`POSE_RATE_HZ`) and `b2_radar.cloud_relay` republishes `/radar/live_points`,
both on `ROS_DOMAIN_ID=7`. `RADAR_MOUNT` publishes the static base_link ->
radar_link. Both relays stamp with the operator's receive time, so pose and
radar share one clock and `pc4`'s clock offset does not matter
(`RADAR_KEEP_STAMP=1` keeps `pc4`'s cloud stamps when clocks are synchronised).
The local bridge only sends subscriptions (zenoh access control), and RIGSA's
bridge only accepts them, so no data goes back towards the robot. If a process
stops or the window closes, everything stops. Logs: `log/remote_b2_*.log`.

Everything on the operator side uses CycloneDDS on `lo`. In a second terminal,
with the environment the launcher prints, start the detector, event log and
panel together:

```bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  CYCLONEDDS_URI=file://$HOME/.local/share/rigsa-remote-b2/cyclonedds-lo.xml \
  ROS_DOMAIN_ID=7 ROS_LOCALHOST_ONLY=0
ros2 launch rigsa_alpha real_b2.launch.py                    # detect on every live cloud
ros2 launch rigsa_alpha real_b2.launch.py continuous:=false  # detect only on panel scans
```

With `continuous:=true` (default) the detector reads `/radar/live_points`
itself, also while the B2 walks, and the panel hides its scan buttons. With
`continuous:=false` it reads `/radar/points`, which the panel fills only
during **Scan once** or **Scan while parked**. There is no site map: the
detector runs without a wall mask and without map bounds, so do not publish a
blank `/map`. Events go to PostgreSQL or, when it is unreachable, to
`~/.ros/rigsa_b2_live_events.db`, which the panel reads too.

**Live B2** draws each confirmed person as a coloured dot with the path they
walked; a lost person's path fades out over 5 s, and continues if the detector
gives them their ID back. Pink pins are saved alerts.

`run_pc4_radar.sh` keeps the radar's clutter removal off (`CLUTTER_REMOVAL=false`)
so walls and furniture show on the obstacle map. The detector's real-radar
tuning comes from room recordings made with clutter removal on, so it drops
static returns itself: `static_doppler:=0.2` (default) removes points whose
radial velocity, after removing the B2's own motion (radar velocity from TF), is
under 0.2 m/s, just under one Doppler bin of `profile_test.cfg` (0.25 m/s).
Without it, a chair is confirmed as a person, and a person who stops beside it
is held on the chair. A person who stands still is dropped too and held in
place for 30 s (`static_hold_s`), as with clutter removal on. The sign of the
TI radial velocity (positive moving away) was checked on the room recordings.
`static_doppler:=0.0` turns the filter off.

### Replay walking recordings

Record every field run on the operator side, then replay it offline through
the same detector and field tuning as `real_b2.launch.py`, with the
recording's own TF:

```bash
ros2 bag record -o ~/rigsa_bags/walk_$(date +%Y%m%d_%H%M) \
  /radar/live_points /tf /tf_static /tracks /alerts /radar/foreground /scene_mark
python3 src/rigsa_alpha/tools/replay_walk.py ~/rigsa_bags/walk_* --expect 1 --svg walk.svg
python3 src/rigsa_alpha/tools/replay_walk.py ~/rigsa_bags/walk_* --expect 1 \
  --sweep static_doppler=0,0.15,0.2,0.3 --sweep reacquire_m=1.5,3.0 --csv runs.csv
```

Each run prints its alerts, confirmed tracks, and *still tracks* (confirmed
but never moved more than 0.6 m in 3 s or more: likely furniture or walls), and
marks runs whose alert count differs from `--expect` (people who walked in the
recording). `--set key=value` overrides any detector parameter; `--sweep`
tries every combination; `--pose-offset S` looks the pose up S seconds later
(negative: earlier) to probe radar/pose timing; `--svg` maps the robot path,
track paths and alerts of the first run. A person walking across the radar's
view (radial velocity near zero) is dropped by `static_doppler` for a moment
and held in place; `reacquire_m` decides whether they keep their ID, so tune
the two together.

### Mark what really happened

Alert counts alone can hide a false alert plus a missed person. While
recording, run `tools/scene_mark.py` in a third terminal with the same
environment as the launch, and type a line the moment something happens:

```bash
python3 src/rigsa_alpha/tools/scene_mark.py
# 1            one person is now in the radar's view (0 = nobody, 2 = two ...)
# s 2 0.5      the person stands on the floor mark 2 m ahead, 0.5 m left of the B2 start
# chair        any other text is a note
```

Marks go on `/scene_mark` (JSON with the press time, so a late recorder still
places them right) and into `~/rigsa_bags/scene_marks.log`. A floor mark lasts
until the next mark; type the people count again when the person walks off.
Measure floor marks from the floor point under the B2's body centre where it
starts, x along its heading, y to its left; do floor-mark scenes before the B2
walks away, since odometry drifts.

`replay_walk.py` reads the marks and an optional `truth.yaml` in the bag
folder (`people: N` replaces `--expect`; `marks: [{t: 4.0, label: people 1}]`
adds forgotten marks, t in seconds from the first cloud), and then also prints:
coverage (frames with the people in view tracked), ghost frames (more tracks
than people), false alerts (raised while the marks say nobody), confirm time
after each arrival, extra IDs, and for floor marks the median error and the
track's median offset (ahead, left). A constant offset across marks points at
the mount. The same columns go to `--csv`; `--svg` draws the floor marks.

### Check each recording on the spot

Right after each scene, check the newest bag before people leave:

```bash
python3 src/rigsa_alpha/tools/check_bag.py --expect 1     # newest folder in ~/rigsa_bags
```

It prints the radar rate, pose coverage, the mount in the bag, the marks, how
far the B2 walked and turned, the replay against the marks and, with enough
walking, the mount calibration. `REDO` lines mean the recording can't be used
for tuning (no pose, no mount, no radar); `NOTE` lines are worth knowing (no
marks, too few turns for calibration, live and replay alert counts differ).
Exit code 1 when anything says `REDO`. `--no-cal` skips the calibration.

### Calibrate the mount and timing from a recording

With clutter removal off, walls are in every frame. `tools/calibrate_mount.py`
fits the radar mount and the radar/pose time offset to them: yaw, pitch (and
the offset) so each static point's Doppler matches the B2's own motion, and,
when the B2 turned at least 45°, the offset and x/y so the accumulated walls
are sharpest. z and roll stay as recorded.

```bash
python3 src/rigsa_alpha/tools/calibrate_mount.py ~/rigsa_bags/walk_empty_* --svg walls.svg
```

Best on "B2 walks, nobody around" with a few turns. It prints the suggested
`RADAR_MOUNT`, the `--pose-offset` for `replay_walk.py`, and for each value the
range scoring within 1 % of the best; "not constrained here" means this
recording can't tell (straight walking can't fix x/y). `walls.svg` shows the
accumulated static returns with the bag mount and the calibrated one. On a
synthetic recording (true yaw 4°, pitch 8°, pose 0.1 s late) it returns 4.1°,
7.9°, -0.10 s; x/y only within ~5 cm. The pose offset is a replay option, not
a live one yet.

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
