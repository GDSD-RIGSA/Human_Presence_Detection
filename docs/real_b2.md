# Real B2: Foxy telemetry, Humble operator

`pc4` (Ubuntu 20.04 / Foxy) publishes TI radar clouds and relays Unitree
odometry to the Humble laptop. The laptop does not join the Unitree domain.
Move the B2 with its dedicated remote. Do not start the simulation bridge,
stand node, or full robot launch.

## Field session quickstart

1. **Start:** during the RIGSA access window, after the
   [one-time operator setup](#remote-read-through-rigsa), run
   `scripts/b2 up` in the operator desktop from the repo root. It starts the
   radar on `pc4` over ssh, the link, the dashboard (with the Unitree messages
   sourced) and the scene marker, then prints a checklist; a red row names its
   fix and `up` exits non-zero. The Humble workspace must already be built
   (`b2_radar`, `rigsa_alpha`). See [one command](#field-session-in-one-command).
   If the checkout does not keep the executable bit (a Windows or OneDrive
   copy), `bash scripts/b2 up` works the same; the panel always starts the
   scripts through `bash`. In WSL, if the checkout is on a Windows drive,
   put `LOG_DIR="$HOME/.local/state/rigsa-b2"` in `local.env`: the scene
   marker needs a named pipe on a Linux filesystem.
2. **Verify:** run `bash scripts/b2 check` to probe the managed parts again
   (`bash scripts/b2 status --json` gives a machine-readable session
   snapshot). In **Live B2**, use the remote for a short translation and
   turn. Check the pose arrow and trail, and that walls stay in place. In
   **Recording**, check for fresh radar (~10 Hz), pose (~20 Hz) and
   `/b2/base_velocity`; missing velocity can silently fall back to TF.
   If a stream is missing or stale, fix the link before collecting scenes.
3. **Calibrate on an empty walk with turns:** record an empty scene with
   at least 45° of turns, then run `python3 src/rigsa_alpha/tools/calibrate_mount.py <bag>`.
   Compare the suggested lag with the default −0.06 s. If it is well
   constrained and differs, enter it under **Settings → Pose offset** (or
   set `POSE_OFFSET_S` in `local.env` and restart the dashboard).
   See [calibration](#calibrate-the-mount-and-timing-from-a-recording).
4. **Check `CLUTTER_REMOVAL=auto` if testing it:** leave clutter removal off
   for calibration, then follow the [field check](#field-check-verify-live-ti-cli-switching).
   In a managed session, save with `bash scripts/b2 set CLUTTER_REMOVAL auto`
   and apply with `bash scripts/b2 restart radar`.
   Compare parked wall returns with clutter removal off and on, then check
   that it switches off as the B2 moves and back on after parking. Save the
   driver log and cloud capture together.
5. **Record and label:** start each scene from **Recording → Scene preset**.
   For a terminal-only session, start with `bash scripts/b2 up --no-panel`
   and use the [CLI recording commands](#field-session-in-one-command).
   With the B2 parked, record slow walkers (including sideways passes and
   shuffling) and people fidgeting without moving their feet. Mark `people 0`
   when empty, update the count as it changes, and use `person NAME X Y`
   at measured waypoints. Include passers-by, even in planned empty scenes;
   add missed entry and exit marks to `truth.yaml` when you can confirm them.
   **Stop**, wait for the labels to save, then use **Past recordings → Check bag**.
   Re-record a scene marked `REDO` before people leave.
6. **Audit:** from the repo root run
   `python3 src/rigsa_alpha/tools/audit_options.py --slices <labelled-bag-folder> --csv audit.csv`.
   Compare 0 s and the calibrated offset (use `--pose-offset=0,<seconds>`
   if it is not −0.06 s). **Default helps/hurts** describes the current
   default versus its reverted value; **no effect** only means no difference
   on these bags. **Try promoting** means record more targeted evidence,
   not enable it in the field. Read the match counts: a `-` flag means
   the variant lost a person check, which matters more than fewer alerts.
   See [verdict details](#next-field-session-recordings-to-make).
7. **Stop:** `scripts/b2 down` closes the recording, stops the dashboard, the
   link and the radar on `pc4`.

## Operator panel

The panel opens on **Live B2**. Each tab answers one question:

- **Connection:** *is it working?* A checklist refreshes every 5 s. Each row
  is **PASS**, **FAIL** or **—** (unknown) with its value and a one-line fix.
  The first rows come from `scripts/b2 status --json` (pc4 reachable, tunnel,
  bridge, clocks, …); the panel adds what it hears itself: radar, pose and
  `/sportmodestate` rates, hardware clutter-removal mode (read from the
  `clutter_removal` field of the cloud; unknown if the field is missing) and
  the radar stamp offset (receive time − cloud stamp). If `scripts/b2` is
  missing or fails, the top row turns red with the error; the ROS rows still
  work. A red **Radar degraded / reconnecting** banner shows above all tabs
  when a part is reconnecting, or when the link is up but the radar rate is 0
  (the detector's own pose-stall and backlog messages keep their line under
  the alert card). **Start** runs `b2 up --no-panel` (enabled only when
  nothing is running; a panel you started by hand next to it is fine, but a
  hand-started dashboard, link or recorder makes it refuse); **Restart radar**
  and **Restart link** run `b2 restart radar|link` and are enabled only while
  a session started by `scripts/b2 up` exists (`"managed": true` in
  `b2 status --json`). Commands run in the background through `bash`, each in
  its own process group: when one times out or the panel closes, the whole
  command is stopped (an `up` cut short this way stops what it had started).
  The result line shows the last output line, and hovering it shows everything.
- **Settings:** the only things an operator should change, saved in
  `local.env` (other lines and comments are kept).
  - *Hardware clutter removal* Off or Auto (`CLUTTER_REMOVAL`). Saving does
    not restart anything; press **Restart radar to apply**.
  - *Pose offset* in seconds, between −5 and 5 (`POSE_OFFSET_S`, default
    −0.06). Saving applies
    it to the running detector (`ros2 param set /rigsa_detector pose_offset_s`).
    If the detector or `ros2` cannot be reached it says
    **Restart dashboard to apply** (`scripts/b2 restart dash`); the saved value
    is used on the next start.
  - *Recording scene presets* are listed read-only; edit them in
    `field_recording.py`.
- **Alerts:** *who is there, and have I dealt with it?* One row per confirmed
  person: ID, distance, bearing, time since their last radar return, and
  **Held** (kept while stationary) or **Moving**. Unacknowledged people are
  highlighted amber (**NEW**) and a new alert beeps once (tick **Mute alert
  sound** to silence). **Acknowledge selected** and **Ack all** send the same
  acknowledgement as the alert card; the state stays when the row updates and
  is cleared when the event log starts a new run. The saved-events table
  on the right is unchanged.
- **Live B2** map, with the odometry trail, radar returns, obstacle cells, live
  people and saved alert pins:
  - *Rotation:* **B2 heading up** turns the map so the B2 always faces up (the
    heading is low-passed and ignores wobble under 2°). **⟲** and **⟳** turn it
    15° counter-clockwise or clockwise and leave heading up; **North up** resets
    to odometry +y up. A turned map shows a compass (N is +y, E is +x) and the
    grid spacing in the title instead of tick numbers; text stays upright.
    Scroll zooms, dragging pans along the screen, **Follow B2** keeps the B2 in
    the middle. If the B2 pose is lost, heading-up freezes at the last
    orientation until a pose returns. The choice lasts while the panel runs;
    it is not saved in `local.env`.
  - *Motion indicator* starts in the bottom-left corner and moves to a clearer
    corner if it would cover a person. It shows **PARKED** (below 0.05 m/s and
    0.05 rad/s for 1 s), **MOVING**, **ROTATING** (turning, under 0.1 m/s) or
    **PIVOTING** (walking while turning), with speed, turn rate, the direction
    of travel against the B2's nose and what the detector sees meanwhile.
    Parked says *Standing people visible* only while the clouds are tagged
    clutter removal on (`1.0`, seen within 1 s); otherwise *Slow walkers
    detected after ~4 s; standing still people only if seen moving first*. The
    other three say *Moving people only; people who stand still are held 30 s*.
    Motion comes from `/b2/base_velocity`, else from differentiating the
    odometry pose; with neither (older than 0.5 s) it shows grey *Motion
    unknown*. Moving or turning starts at 0.10 m/s or 0.10 rad/s and holds
    down to 0.05; one moving state replaces another after 0.6 s.
  - *3D B2* shows the robot's tilt, reported body height and Unitree's B2
    model in a map corner. The front lidar follows the map arrow in every
    rotation mode. A blue ground arrow shows travel; an orange arc shows a
    turn. Mode and gait are shown as numbers when their meaning is not known.
    **Legs: standing pose (no joint data)** means the legs show a reference
    stance, not the robot's current joint positions. When the robot reports
    foot loads, green means at least 20 in its telemetry units and amber
    means below that threshold. Use the colours as a glance aid, not a
    balance warning. Without the Unitree feed, odometry and velocity still
    update the preview but height is not shown. **Stale** greys out the last
    pose after 1 s without an update. The view moves or temporarily clears
    itself if its corners are occupied. Use **3D B2** to hide or show it.
  - *Stored trail of a person:* click a row of **Recent events** (or a person
    in the **Alerts** tab) to see where that person walked as a faded dashed
    line in their colour, with a ring at the start, a square at the last
    position seen, a pink diamond at the alert and a label with ID and alert
    time. It works after the person's track has timed out, for older events
    and after a panel restart, because the event log stores each alerted
    person's path (a point every 0.2 m, or every 0.5 s once the person moved
    5 cm; at most the newest 2000 per person; updated until the track is
    dropped). The line breaks where
    the track jumped. The trail stays until you click another row, click the
    same row again, press **Esc**, or press **Clear trail**. The map moves only
    if the trail is not already on screen. Events stored before this feature
    show *Trail: none stored*. `show_events --path ROW` prints a stored path.
- **New patrol run…** (under the event-log line, every tab): asks for
  confirmation, then the event log starts run N+1 (SQLite fallback and
  PostgreSQL alike); it stays after the panel restarts. The dialog warns if run
  N still has unacknowledged alerts: they keep their status NEW in the
  database and are listed by `show_events --run N`. The run label, **Recent
  events** and **Alerts** switch to the new run; the live person trails, saved
  alert pins and any selected trail leave the map. The obstacle map, the B2
  odometry trail and the detector are not reset. The button is off while the
  event log is not running; if it cannot save waiting events it refuses and
  the panel shows why.
- **Radar** and **Recording** are as before.

### Regenerate the 3D preview model

The preview ships a reduced copy of the
[Unitree MuJoCo B2 model](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/b2)
under [Unitree's BSD-3-Clause license](../src/rigsa_alpha/rigsa_alpha/assets/LICENSE.unitree_b2).
In a separate Python environment, install `numpy`, `Pillow`, `trimesh==4.6.13` and
`fast-simplification==0.1.12`, then run from the RIGSA repo root:

```sh
python src/rigsa_alpha/tools/build_b2_model.py \
  /path/to/unitree_mujoco/unitree_robots/b2/b2.xml \
  src/rigsa_alpha/rigsa_alpha/assets/b2_lowpoly.npz
```

Use the upstream revision linked above and retain its license beside the asset.
The B2 MJCF's `home` key folds the legs, so the preview uses the standing
joint angles from Unitree's
[`UNITREE_B2_CFG`](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py).
The panel does not need MuJoCo or mesh-building tools.

## Field defaults at a glance

These are the live B2 settings, not the generic detector defaults.
See [`real_b2.launch.py`](../src/rigsa_alpha/launch/real_b2.launch.py)
for the options you can set at launch.

| Option | Value | What it does | Evidence |
| --- | --- | --- | --- |
| `continuous`, `pose_offset_s` | on, −0.06 s | Detect while walking; look up pose and velocity earlier | [Link](#remote-read-through-rigsa), [calibration](#calibrate-the-mount-and-timing-from-a-recording) |
| `CLUTTER_REMOVAL` (`pc4`) | off (`false`) | Keep stationary returns for alignment; `auto` is opt-in | [Automatic clutter removal](#opt-in-to-automatic-hardware-clutter-removal-on-pc4) |
| `static_doppler`, `height_band` | 0.3 m/s, off | Drop static returns after motion correction; don't cut on drifting height | [Static and identity filters](#field-detector-tuning) |
| `parked_slow_mover` | on | Look for sustained slow walking while parked when hardware clutter removal is off or not confirmed | [Slow people while parked](#slow-people-while-parked) |
| `b2_velocity`, `adaptive_static_doppler`, `wrap_static_doppler` | on | Prefer B2 velocity with TF fallback; widen static cutoff at speed and reject aliases | [Patrol-speed tests](#patrol-speed-ego-compensation-field-defaults) |
| `ghost_filter`, `ghost_ratio` | on, 2.0 | Reject weaker echoes near confirmed people | [Static and identity filters](#field-detector-tuning) |
| `min_points_per_m`, `min_points_r0` | 6 extra points/m beyond 4.5 m | Require more returns from distant clusters | [Static and identity filters](#field-detector-tuning) |
| `max_range`, `new_track_min_points`, `tracker` | 6.5 m, 10 points, Kalman | Limit weak far returns; seed from accumulated points | [Detector tests](#people-and-nuisance-checks), [room parameters](../src/rigsa_alpha/params/room_improved.yaml) |
| `lost_after`, `reacquire_m`, `static_hold_s` | 6 s, 4 m, 30 s | Keep IDs through gaps and hold people who stop | [Static and identity filters](#field-detector-tuning) |
| `doppler_check_m`, `doppler_period` | 0.15 m, 4.0 m/s | Check displacement against Doppler, allowing an observed wrap | [Doppler wrap check](#doppler-wrap-check) |
| `track_refresh_doppler`, `track_refresh_doppler_weak` | 0.24 m/s, 0.125 m/s | Refresh confirmed tracks with nearby slow returns | [Tracking and confirmation](#tracking-and-confirmation) |
| `radial_reacquire` | on | Reuse a briefly coasting ID | [Tracking and confirmation](#tracking-and-confirmation) |
| `kf_tentative_jump_m`, `clutter_confirm_m` | 2.5 m, 0.25 m | Stop weak coasts stealing new returns; defer far clutter with weak motion | [Tracking and confirmation](#tracking-and-confirmation) |
| `clutter_map_hits`, `id_merge_m`, `id_merge_hits` | 15, 2.5 m, 3 of 8 | Learn static clutter; let a nearby weaker echo share a confirmed ID | [Clutter and ID merging](#clutter-and-id-merging) |
| `ghost_behind_doppler`, `kf_doppler_update`, `report_doppler_sigma`, `ego_doppler_fit`, `parked_echo_filter`, `kf_max_jump_m` | off | Experimental settings; compare offline before trying in the field | [Tuning notes](#field-detector-tuning), [audit](#next-field-session-recordings-to-make) |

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
ssh <B2_SSH>                          # once: accept pc4's host key (see below), then exit
scripts/b2 up                         # every session: pc4 radar + link + dashboard + checklist
scripts/b2 down                       # end of the session
```

**Host key.** The scripts run ssh with `StrictHostKeyChecking=yes` and
`BatchMode=yes`, so they never ask and never trust a new key by themselves:
before the first `up`, connect once by hand to the `B2_SSH` account (default in
`scripts/b2_common.sh`, override in `local.env`) during an access window, compare the
fingerprint ssh prints with the one RIGSA gives you, answer `yes` and exit. That
writes `~/.ssh/known_hosts`. Without it `up` stops with "Host key verification
failed" and the hint `pc4 host key not accepted yet`. If the key on `pc4`
legitimately changed, remove the old entry with `ssh-keygen -R <host>` and repeat.

`scripts/b2 up` is the supported way. The pieces it runs are still there for
debugging: `scripts/run_remote_b2.sh --check` verifies `map -> base_link` for
10 s and reports the radar rate, and `scripts/run_remote_b2.sh` runs the link
alone until Ctrl+C (`RADAR_MOUNT="x y z yaw pitch roll"` overrides the mount).

`pc4` (Foxy). `scripts/b2` starts the radar there itself: it pipes
`scripts/run_pc4_radar.sh` to `ssh <pc4> bash -s -- --managed-start`, so `pc4`
needs the repo checkout only for the radar driver, never for this script. The
radar runs detached from the ssh session (own process group, log in
`~/.local/state/rigsa-pc4-radar/radar.log`) and the same guards apply as when
run by hand. To run it by hand:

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
session. The default profile is `radar_cfg/profile_dense2_32_nomobf.cfg` under
`PC4_REPO`; when `pc4`'s checkout predates it, `--check` reports it unreadable:
copy it along with the script, or set `RADAR_CFG` to the copy in
`~/radar_tests/`.

### Opt in to automatic hardware clutter removal on `pc4`

The default is `CLUTTER_REMOVAL=false`; keep it off for mount and wall
alignment checks. `true` forces it on. To enable automatic switching, use the
native Foxy Unitree message overlay (omit `UNITREE_SETUP` if already sourced):

```bash
export CLUTTER_REMOVAL=auto
export UNITREE_SETUP=/path/to/native/unitree_ros2/install/setup.bash
# Only if the local mirror publishes the low-frequency name instead:
# export RADAR_MOTION_TOPIC=/lf/sportmodestate
scripts/run_pc4_radar.sh --check
scripts/run_pc4_radar.sh
```

Auto starts off. It switches on after 1 s continuously below 0.05 m/s at the
radar and 0.05 rad/s yaw, and switches off when speed exceeds 0.08 m/s, yaw
exceeds 0.1 rad/s, or the motion feed goes stale for 0.5 s. The speed at the
radar includes the yaw motion of the mount 0.34 m ahead of the base. Between
the thresholds, the current mode is held. Without the Unitree type or fresh
local motion samples, clutter removal stays off.

On `pc4`, `/operator/status` reports `clutter_removal` (`off`, `on`, or
`switching`) and `clutter_removal_reason` (`parked`, `moving`, `motion stale`,
or `manual` for forced modes). A CLI or message-type failure adds
`clutter_removal_error` and disables auto until restart. A rejected live off
command is retried once with the sensor stopped; if the driver cannot
confirm off, it sends `sensorStop` instead of claiming the mode is off.

The one-way bridge does not carry `/operator/status`, so use the radar cloud
to check mode on the operator PC or in a recording. Each nonempty
`/radar/live_points` cloud has a float32 `clutter_removal` column: `0.0` means
off, `1.0` on, and `0.5` unconfirmed. The driver tags both directions
unconfirmed from the CLI write through the `Done` reply and frame margin;
consumers treat `0.5` as off. Empty clouds have the same field layout without
a per-point value.

#### Field check: verify live TI CLI switching

1. During the RIGSA window, park the B2 in view of a stationary wall with no
   one crossing the beam. Start once with `CLUTTER_REMOVAL=false` and record
   5 s of the zero-Doppler counts below. Stop the driver, then repeat with
   `CLUTTER_REMOVAL=auto` in the same spot and orientation. If `entorno.sh`
   selects the in-person channel (`0 eth0`), set `RADAR_ALLOW_IN_TEST=1`
   only with RIGSA's agreement; the radar still uses the loopback mirror.
2. On `pc4`, look for `CLI "clutterRemoval 0" -> Done` at startup and
   `CLI "clutterRemoval 1" -> Done` after the B2 has parked. In another Foxy
   terminal, substitute the launcher’s printed `local DDS config` URI:

   ```bash
   source /opt/ros/foxy/setup.bash
   export ROS_DOMAIN_ID=42 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_LOCALHOST_ONLY=0
   export CYCLONEDDS_URI=file:///path/printed/by/the/launcher.xml
   ros2 topic echo /operator/status std_msgs/msg/String
   ```

   Expect `on` / `parked` after confirmation. The brief `switching` interval
   is easier to see in the cloud tags than in the 1 Hz status.
3. On the Humble operator PC with `scripts/run_remote_b2.sh` running (domain
   7), use the DDS settings printed by the launcher in a separate terminal.
   Start the probe before the radar when checking startup:

   ```bash
   source /opt/ros/humble/setup.bash
   export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=7 ROS_LOCALHOST_ONLY=0
   export CYCLONEDDS_URI=file:///path/printed/by/the/operator/launcher.xml
   python3 - <<'PY'
   import rclpy
   from rclpy.qos import qos_profile_sensor_data
   from sensor_msgs.msg import PointCloud2
   from sensor_msgs_py import point_cloud2

   def report(msg):
       rows = point_cloud2.read_points(msg, field_names=('velocity', 'clutter_removal'))
       print(f'{msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}',
             f'tag={rows["clutter_removal"][0] if len(rows) else "-"}',
             f'zero={sum(rows["velocity"] == 0.0)}/{len(rows)}', flush=True)

   rclpy.init()
   node = rclpy.create_node('clutter_field_check')
   node.create_subscription(PointCloud2, '/radar/live_points', report, qos_profile_sensor_data)
   rclpy.spin(node)
   PY
   ```

   Compare 5 s of `zero` counts for the parked `0.0` baseline and parked
   `1.0` run: zero-Doppler wall returns should largely disappear with
   clutter removal on. Note the CLI reply and the first confirmed cloud time;
   `Done` alone does not establish that the DSP changed the output.
4. With authorized motion, walk or turn the B2. Expect `CLI "clutterRemoval
   0" -> Done` without waiting for parking, `0.5` then `0.0`, and `off` /
   `moving`. Park again for at least 1 s; expect `0.5` then `1.0` and the
   zero-Doppler count to drop again. If RIGSA can pause just the local
   motion stream while the B2 is parked, verify `off` / `motion stale` and
   returning zero-Doppler points. Resume the stream and verify the full
   parking dwell before rearming. Save the driver log and the cloud capture
   together. End a managed session with `scripts/b2 down`; use **Ctrl+C**
   only for a driver started directly on `pc4`. Confirm the radar stops onsite.

The operator launcher checks the access window over SSH, opens the tunnel and
runs a local client bridge on a loopback-only domain (42). From there,
`b2_live_pose tap | relay` publishes `/tf` map -> base_link, `/b2/base_velocity`,
and sampled `/sportmodestate` (20 Hz, `POSE_RATE_HZ`). The cloud relay
republishes `/radar/live_points`, and the launcher publishes the static
base_link -> radar_link transform. These are all on `ROS_DOMAIN_ID=7`.
`RADAR_MOUNT` sets the static transform (default `0.34 0 0.30 0 0 3.14159`:
the board is mounted upside down, so roll 180°; `RADAR_MOUNT=` publishes none).
TF, base velocity and radar clouds carry the operator's receive time, so they
share one clock and `pc4`'s clock offset does not matter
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

### Field session in one command

`scripts/b2` runs the whole real-B2 session, the radar on `pc4` included:

```bash
scripts/b2 up [--no-panel]            # radar on pc4, link, dashboard, marker, supervisor, checklist
scripts/b2 status [--json]            # parts and checks (--json: the object the panel reads)
scripts/b2 check                      # probe pc4 now and print the checklist
scripts/b2 restart radar|link|dash|all
scripts/b2 logs radar|link|dash|marker|rec|supervisor
scripts/b2 set CLUTTER_REMOVAL auto   # write local.env; restart radar to apply
scripts/b2 rec walk                   # start a scene (instead of recording in the panel)
scripts/b2 mark 2                     # two people now in view
scripts/b2 stop-rec                   # close and print the bag check command
scripts/b2 down                       # recording closed first, then everything, the pc4 radar last
```

`bash scripts/b2 <command>` is equivalent when the file is not executable (a
checkout that dropped the bit); `scripts/b2 status --json` also reports
`"managed"`, true while a session started by `up` exists.

**Checklist.** `up` and `check` print one row per check (`OK`, `FAIL` or `N/A`)
with a one-line fix on every row that is not OK. `up` and `check` exit non-zero
when a required check is not OK: pc4 reachable over ssh (`ssh_pc4`), RIGSA's
guard on pc4 (`pc4_guard`), the radar process (`radar_process`), the ssh
tunnel (`tunnel`), the local zenoh bridge (`bridge`) and the Unitree messages
for the dashboard and recorder (`unitree_env`). The pc4 clock offset
(`clock_offset_pc4`) is reported but not required: clouds are restamped on
receive, so a pc4 clock that is hours off does not harm the panel. A refused
guard (`~/sdk/entorno.sh` not on the mirror, or an in-person test without
`RADAR_ALLOW_IN_TEST=1`) is shown red and the radar is *not* started; the link
and dashboard still start and the guard is never bypassed, so fix it with RIGSA
and run `scripts/b2 restart radar`.

**Supervisor.** `up` starts a supervisor that watches the ssh tunnel, the
bridge, the relays (together: the link) and the radar process on `pc4`. When
one stops it is restarted after 1, 2, 5, 10, then every 30 s; a part that ran
60 s steadily starts over at 1 s. While waiting, its state in `status` is
`reconnecting` with `restarts` and `last_error` (for example "no B2 access
window is open"). A refused guard is not retried. `scripts/b2 down` always
wins: nothing is restarted once it has started, and it waits for a restart in
progress. The dashboard and marker are not restarted (closing the panel is
legitimate): they show `failed` until `scripts/b2 restart dash`. If `down`
cannot reach `pc4` to stop the radar it says so and exits non-zero; run
`scripts/b2 down` again once the access window is open.

**Settings** are in the environment or `<repo>/local.env`: `CLUTTER_REMOVAL`
(`false` default, `auto`; `true` also works from the file), `POSE_OFFSET_S`
(default −0.06), `RADAR_ALLOW_IN_TEST` (default 0, only with RIGSA's
agreement), `B2_SSH`, and for `pc4` `PC4_REPO`, `RADAR_CFG` and
`PC4_UNITREE_SETUP` (the Foxy overlay for `auto`). `scripts/b2 set` edits only
the settings line and keeps the rest of `local.env`. `CLUTTER_REMOVAL`
applies on `scripts/b2 restart radar`, `POSE_OFFSET_S` on
`scripts/b2 restart dash`. `scripts/b2_session.sh` stays as the lower-level
tool (`start`/`stop` without the radar and supervisor, `rec`, `mark`,
`stop-rec`, `restart-dash`).

1. Open **Recording** in the real-B2 dashboard. Choose a scene preset or enter
   a custom name. The preset shows the suggested people count and what to do.
2. Click **Start**. Check the elapsed time, bag size and live topic rates. Do
   not use a scene showing missing or stale radar, pose or base velocity
   without checking the operator link and re-recording as needed.
3. Use the **people** buttons when the count in view changes. Mark entries,
   crossings and the B2's movement with the scene buttons. Add anything else
   with the note box (`person NAME X Y` for a named waypoint, `s X Y` for a
   standing spot). **people 3+** records `people 3`; for a higher exact count
   enter `people N` as a note.
4. Click **Stop** and wait for the bag path and confirmation that labels were
   saved. Closing or restarting the dashboard also stops its own recording.
   On **Past recordings**, select the bag and click **Check bag**, then
   **Score**. The report appears in the tab while the panel stays usable.
   **Refresh** picks up bags added separately.

Bags are saved in `BAG_DIR` (default `~/rigsa_bags`) as
`<date>_<time>_<scene>`. The panel writes `truth.yaml` in the bag directory.
Time zero is the first radar cloud received by the recorder; a mark pressed
before that can have a negative time. The file is the only replay source for
marks (`bag_marks: false`), so the copy on `/scene_mark` is not counted twice.
The file's `people` is the maximum explicit count, or the preset count if no
count was marked. For a custom scene without a count it is unknown. If
distinct people took turns rather than appearing together, correct `people`
in the file to the number of distinct people for alert scoring.

The panel and CLI record radar, TF, alerts, scene marks, base velocity and
sampled `/sportmodestate`. Replay recomputes tracks; the original B2 state
message keeps its stamp, which may be unset. Set `RECORD_RAW_STATE=1` to also
record the full-rate state (around 500 Hz, large) into `$BAG_DIR/raw/`. Set
`BAG_DIR`, `RECORD_RAW_STATE` or `DASH_ARGS` in `local.env` before starting the
session. If launching the dashboard by hand, export the recording settings
and source the Unitree message overlay at
`${RIGSA_REMOTE_DIR:-$HOME/.local/share/rigsa-remote-b2}/unitree_ws/install/setup.bash`
in that terminal.

**CLI fallback:** `scripts/b2 rec <scene>`, `mark <N|s X Y|note>`, and
`stop-rec` (also `scripts/b2_session.sh`) still work; do not run both
recorders at once. The CLI leaves its marks in the bag. Run the check command
printed by `stop-rec`; append `--expect` followed by the number of distinct
people in the scene to check the total alert count. The session is
detached from the terminal. Use `scripts/b2 logs <part>` to read
`$LOG_DIR/session_*.log` (`log/` in the repo by default).

**Live B2** draws each confirmed person as a coloured dot with the path they
walked; a lost person's path fades out over 5 s, and continues if the detector
gives them their ID back. When an ID jumps farther than 1.5 m between two
reports, or faster than 2.5 m/s, the line breaks there instead of drawing a
straight segment across the map: that is usually someone else who took the ID
(see the known limits). Pink pins are saved alerts: the map hides them
after 30 s by default, but the event table keeps them.

Moving dots and alert pins account for the age of the radar returns. The
first reports of an isolated walker use their measured pace when it agrees
with the direction the tracker sees. This reduces early lag without changing
who alerts or which ID they get. Broad or combined blobs are not projected
forward: a reflection joining a track can look like motion. While the B2
walks, a jump between angle bins can also look like a sideways step; the
pin is not projected sideways when Doppler instead indicates slow motion
toward or away from the radar. With no matching return, the dot stays
where it was last reported.

**Radar degraded: no stamped B2 pose, detection paused** means incoming radar
clouds have waited three seconds without a matching B2 pose. Do not rely on
detection while this warning is shown. Check the B2 pose/telemetry link; the
panel shows **Radar recovered** when timestamped poses return, with the stall
duration and the number of clouds that used the latest pose instead.

### Accuracy of the live dots and alert pins

Each number pair is **median/p90** from 10 noise seeds per synthetic scene.
XY is distance from the reported map position to the person's true position
at that frame. Positive lag is behind the person, negative is ahead,
measured along their direction of travel. Velocity and heading describe the
internal motion estimate, not the dashboard's *bearing* (the angle to the
person from the B2); the dashboard does not show walking speed or heading.
Heading and lag are omitted for a standing person or when a direction
cannot be measured. IDs were matched one-to-one against the known
trajectories, within 1.5 m. Errors use the matched reports, not frames
without a match. Time to first dot starts at the first simulated returns.
Arrows mark before → after; a single pair is unchanged to the precision
shown.

| Scenario | Dot XY (m) | Alert XY (m) | Lag (s) | Velocity error (m/s) | Heading error (°) | ID switches | First dot (s) |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| Parked B2, approaching | .105/.210 → .064/.093 | .227/.239 → .057/.076 | .080/.161 → .046/.071 | .187/.619 → .142/.201 | .52/2.06 | 0 | .50/.50 |
| Parked B2, receding | .086/.211 → .057/.077 | .237/.247 → .060/.077 | .064/.161 → .041/.057 | .158/.592 → .106/.159 | .50/1.93 | 0 | .50/.50 |
| Parked B2, two people crossing | .018/.107 → .018/.090 | .171/.183 → .066/.180 | .008/.116 → .008/.098 | .020/.246 → .020/.214 | .58/1.96 | 0 | .50/.60 |
| Parked B2, close sideways pass | .173/.219 → .069/.203 | .210/.219 → .051/.068 | .144/.182 → .056/.168 | .229/.672 → .118/.505 | .73/2.95 | 0 | .40/.40 |
| Walking B2, approaching | .126/.212 → .061/.087 | .219/.230 → .049/.054 | .097/.163 → .047/.066 | .285/.739 → .144/.189 | .63/2.22 | 0 | .50/.50 |
| Turning B2, approaching | .055/.132 → .038/.055 | .145/.158 → .044/.055 | .066/.163 → .045/.066 | .098/.379 → .078/.126 | 1.22/5.53 | 0 | .50/.50 |
| Walking B2, stop and hold | .067/.084 → .067/.083 | .099/.107 → .024/.047 | .083/.209 → .054/.209 | .000/.298 → .000/.261 | 1.74/5.83 | 0 | .50/.50 |
| Walking and turning, pose 70 ms late | .044/.139 → .027/.042 | .150/.166 → .020/.028 | .036/.132 → .010/.029 | .145/.503 → .108/.170 | 1.46/3.37 | 0 | .50/.50 |
| Walking B2, sparse returns | .042/.084 → .037/.073 | .064/.097 → .058/.097 | .087/.177 → .015/.163 | .194/.377 → .105/.377 | 4.59/12.03 | 0 | .60/.70 |
| Walker at 5–6 m, fine angle | .017/.031 | .024/.039 → .022/.036 | .024/.054 | .038/.060 | 2.24/4.09 | 0 | 1.10/1.10 |
| Parked B2, near oblique, 15° bins | .133/.197 → .094/.176 | .140/.152 → .073/.083 | .141/.208 → .087/.154 | .232/.609 → .221/.479 | 10.19/33.44 | 0 | .40/.40 |
| Parked B2, far oblique, 15° bins | .545/.655 → .544/.636 | .679/.681 → .656/.657 | −.054/.021 → −.077/−.055 | .221/.428 → .214/.225 | 13.61/13.61 | 0 | .50/.50 |
| Parked B2, 6° off a bin centre | .533/.600 → .533/.576 | .613/.614 → .587/.588 | .046/.134 → .015/.043 | .156/.493 → .133/.165 | 6.09/6.09 | 0 | .40/.40 |
| Parked B2, sideways across 15° bins | .556/1.150 | .105/.131 | .481/1.000 | 1.010/1.150 | 11.14/75.50 | 0 | .50/.50 |
| Walking B2, 15° bins | .229/.364 → .170/.364 | .283/.299 → .168/.180 | .099/.219 → .085/.219 | .514/.728 → .512/.526 | 23.08/23.26 | 0 | .50/.50 |
| Turning B2, 15° bins and late pose | .240/.298 | .305/.322 | .183/.223 | .206/.426 | 10.25/18.06 | 0 | .50/.50 |
| Two people crossing, 15° bins | .259/.722 | .142/.434 → .118/.434 | .188/.486 | .480/.657 → .480/.651 | 25.98/37.44 | 9 | .55/.61 |
| Hidden from radar for 1.3 s, 15° bins | .524/.787 | .127/.131 → .034/.049 | .125/.862 → .058/.862 | .330/.738 → .327/.738 | 24.26/49.39 | 0 | .50/.50 |
| Hardware clutter removal on, stop and hold | .471/.562 | .501/.504 → .475/.477 | .185/.314 → .169/.314 | .390/.790 → .310/.790 | 23.21/45.88 | 0 | .50/.50 |
| Hardware clutter removal on, slow walk | .281/.283 | .284/.286 | .078/.174 → .078/.171 | .012/.089 | .00/.00 | 0 | .40/.40 |
| Hardware clutter removal on, standing and moving arms | .280/.281 | .280/.280 | — | .008/.023 | — | 0 | .40/.40 |

The first ten rows recreate the original fine-angle comparison (2,258
paired reports): median/p95 XY error was .179/.293 m before the original
return-age correction, .057/.180 m with it, and .044/.114 m with the
first-report correction. Mean velocity error on those same rows fell from
.131 to .088 m/s. The correction only shortens the initial smoothing lag
along an already observed direction; it does not change confirmation time
or take over when another nearby return may belong to a second person.
In two slow-walker trials with a walking B2 (0.2 and 0.3 m/s), jumps
between angle bins made early reports overshoot the walkers. Checking the
apparent sideways pace against Doppler brought the alert errors down from
0.54 and 0.50 m to 0.26 and 0.25 m, both below the 0.33 m errors before
the first-report correction. Alert times and IDs stayed the same, and
the 21 rows above were unchanged.

- **Bearing sets the accuracy limit at distance.** A 15° bin can put a dot
  roughly 0.8 m to the side at 6 m, even at the correct range. The far
  oblique walker was off laterally by 0.54 m at the median; the radial
  offset was only 0.03 m. Approaching and receding walkers showed opposite
  radial errors (about +0.10 m and −0.08 m before the correction), consistent
  with smoothing lag rather than a fixed range calibration error.
- **A held dot is the last supported place, not a live position.** Held
  error in the ordinary stop was .068/.082 m; with 15° bins and hardware
  clutter removal it was .471/.498 m. The dot was .730/.969 m from the
  walker during a 1.3 s occlusion, despite keeping the same ID. The first
  fresh report jumped 1.248/1.267 m from the frozen dot and was still
  .408/.411 m from the walker. Projecting it into an unseen area would also
  move the dot for someone who actually stopped.
- **Field recordings check detection, not absolute map accuracy.** The
  eight labelled slices have headcounts, but no timed, measured person
  positions. There is no ground-truth XY, velocity, heading, along-path
  lag, or per-person ID-switch rate to report for these slices. At both
  −0.06 and 0 s, the *count* reached the marked number in 0.05 s in
  `walk_toward`, and in 1.52 s and 7.97 s after the one- and two-person
  marks in `walk_toward_live`. These are delays from human marks, not
  entry-to-detection times. For the 11 changed reports with a nearby radar
  path to compare against, the distance to that path was .163/.207 m before
  and .137/.208 m after. This is too little evidence to infer field gains.
  Log measured `person NAME X Y` waypoints during walks, turns and holds to
  measure absolute accuracy.
- **Detection checks:** replay with pose offsets −0.10, −0.08, −0.06,
  −0.04, 0 and +0.10 s kept the same false alerts, extra IDs, coverage,
  alerts, recent radar evidence and 10/10 rooms with one alert per person.
  A sweep of 288 synthetic checks, with 30 fresh noise seeds and 30 with
  perturbed returns and B2 position, kept the same alert times and IDs,
  including nuisance alerts.

### Field detector tuning

`run_pc4_radar.sh` runs the field profile `radar_cfg/profile_dense2_32_nomobf.cfg`
(`profile_test.cfg` with range peak grouping off, so more points per person and
a near-range cut at about 0.5 m, and 32 loops, so ~0.125 m/s Doppler bins).
It defaults to clutter removal off (`CLUTTER_REMOVAL=false`) so walls and
furniture show on the obstacle map. See the
[pc4 auto instructions](#opt-in-to-automatic-hardware-clutter-removal-on-pc4)
for field testing the automatic mode. When a B2 cloud is tagged off or
switching, or has no tag, the detector drops static returns itself:
`static_doppler:=0.3` (default) removes points whose radial velocity, after
removing the B2's own motion, is under 0.3 m/s. The detector uses the B2's
reported body velocity rotated by IMU heading, plus the motion from turning
with the antenna ahead of the base. If the last velocity sample at the pose
time is more than 150 ms old, it uses the antenna's motion from TF.
Doppler clouds with neither estimate are ignored rather than letting
unfiltered clutter feed the detector. At higher speeds the static filter
allows for motion-estimation error and removes static returns aliased across
the radar's Doppler limit.
In the original room check without the filter, a chair confirmed as a
person, and a person who stopped beside it was held on the chair. The filter
also drops a person's returns once they stop; an existing track can hold in
place for 30 s (`static_hold_s`), as with clutter removal on. The sign of the
TI radial velocity (positive moving away) was checked on the room recordings.
`static_doppler:=0.0` turns the filter off. The other field defaults
(`detection.REAL_B2_FIELD`, shared with `replay_walk.py`): ghost filter on with
ratio 2.0, no height band (odometry z drifts), and `min_points_per_m:=6` from
`min_points_r0:=4.5` m on against weak far ghosts. `lost_after:=6.0` and
`reacquire_m:=4.0` help keep the same ID through gaps. `doppler_check_m:=0.15`
defers confirmation when a track has moved more than 0.15 m radially against
its points' Doppler; `doppler_check_m:=0.0` turns this check off.
`reacquire_predict_s` (predict where a lost person went using their last
velocity) stays off. Use `--set key=value` to override these settings in
`score_field.py` or `replay_walk.py`.

`ego_doppler_fit:=true` (experimental, off by default) refines the TF
velocity from static returns when the bearing spread is sufficient and the
fit reduces the Doppler residual. It does not change cloud placement. It
fit likely static returns better in the original experiment, but it did not
improve detection; the current audit shows less recent-hit coverage at both
offsets. Test offline with `--set ego_doppler_fit=true`.

#### Slow people while parked

`parked_slow_mover` is on by default for parked B2 runs with hardware
clutter removal off, switching, or not reported. It keeps the normal 0.3 m/s
Doppler cutoff in place. After the antenna settles,
the detector can also alert on a supported cluster that travels at least
0.4 m along a roughly straight path, with steady motion for at least three
seconds. The path does not need a separate radial-speed measurement, so it
can include nearly sideways walkers. Returns from known stationary objects
don't count.
A person rocking in place can look like a slow walker for half a swing,
so the steady-motion check helps tell the two apart. In tests, swaying with
0.25–0.4 m amplitude and 5–6 s periods along or across the beam raised no
extra alerts. Slower swings that look steady for three seconds can still
alert. The slow-walking check starts over if the B2 moves or loses its pose.

In five parked scenes with walls and furniture, some with a nearby curtain,
approaching walkers (0.20–0.30 m/s), a tangential walker (0.28 m/s), and a
shuffling person (0.17 m/s average) each alerted once in all 30 seeded and all
30 jittered trials. Alerts took 3.4–4.3 s from the start of motion (median
3.7 s). In additional parked scenes, a walker passing 1 m from a held
person raised a separate alert without moving the held ID. Two slow walkers
1.44 m apart also alerted separately with unequal return counts, while a
simulated angular echo raised no extra alert. Existing person and nuisance
outcomes were unchanged. Turning the default off did not change the
[field replay scores](#score-a-change-on-every-recording) at the four
compared offsets (−0.08, −0.06, −0.04 and 0 s), or the room alert counts.
Those recordings do not establish that the B2 detects real slow walkers.
For the next parked recordings, compare offline with
`score_field.py --set parked_slow_mover=false` or use `audit_options.py`.

#### Hardware clutter removal while parked

On a cloud tagged **on**, the detector skips the software Doppler cutoff
only if its own motion estimate puts the antenna below 0.05 m/s. Switching,
missing and off tags use the ordinary filter, as does an on tag if the
antenna is moving. Confirmed-on clouds never teach the clutter map. The slow
path clears its proof during those clouds; tracks, alerts and held IDs carry
across the change, but a stop must use evidence from the same hardware mode.
No detector launch option is needed.

The parked radar has already removed coherent zero-Doppler clutter.
Keeping the full remaining cloud, as in the room tuning, preserves sparse
people that a second software cutoff can lose. Weak slow returns alone
cannot confirm a new person. Ghost, ID merge and vent checks still run; a
held person hidden by the radar does not give up their ID to a distant
new arrival. A perfectly still person cannot start an alert without moving;
sideways walkers need some radial motion, such as from their legs.

In simulation, 0.1, 0.2 and 0.3 m/s approaching and sideways walkers,
a shuffler and a fidgeting stander each alerted in all 30 seeded and
30 jittered trials. The on-cloud alerts took 0.4–0.5 s, versus the
previous 3.7 s median for the parked slow-motion fallback. The 0.1 m/s
walkers sometimes missed with the fallback, and the small fidget did not
alert without hardware removal. The tested curtain stayed quiet. Fan,
door and vent false alerts did not increase; fan and door motion can
still look like a person. With one to five stale or switching frames
(or a flickering tag), each simulated passer alerted once and kept a
separate ID from the held person in all seeded and jittered trials.

`tools/check_bag.py` reports on/off/switching counts for a B2 recording, and
`tools/replay_walk.py` uses the same tags as live detection. Run
`tools/score_field.py --room-cr-proxy` to compare the field detector at a
fixed parked pose against the original room tuning. The field detector
matched the labelled alert count in 10/10 rooms, versus 9/10 for plain
room tuning (one extra alert in `s7_four`). Room replays and simulation do
not validate switching on the mounted B2; see [known limits](#known-limits).

#### Slow people while the B2 walks

Do not rely on a new alert when a person's motion stays below the compensated
Doppler cutoff. The parked slow-motion check does not run while walking. In
the empty portions of the turning replay, background clusters 4–6.5 m away
appeared to move up to 0.73 m in three seconds at the calibrated pose offset (0.78 m with no
offset), with fitted speeds up to 0.23–0.24 m/s. A person walking at
0.20–0.30 m/s moves only 0.60–0.90 m in the same time. The empty walk also
lacked a sustained three-second stretch of slow, straight travel to validate
a narrower rule. In a synthetic straight walk, a reflection sliding along
an oblique wall also passed the stricter motion check, raising false alerts
in 21 of 30 trials with 15° angle bins (none without the check). Before
enabling a walking slow-motion check, record sustained
straight empty passes and labelled slow walkers at the same speeds and
ranges, with B2 velocity recorded.

#### Patrol-speed ego compensation (field defaults)

`b2_velocity`, `adaptive_static_doppler` and `wrap_static_doppler` are field
defaults (`REAL_B2_FIELD`), so `real_b2.launch.py` and replay use them; set
`KEY:=false` at launch or `--set KEY=false` on replay to compare. `b2_velocity`
uses the B2's planar body velocity rotated by its IMU heading into the
odometry frame. It adds `yaw_speed × mount offset` for the antenna, so a
1.5 rad/s turn in place moves the antenna sideways at 0.51 m/s. If there is
no sample at or within 150 ms before the pose lookup time, compensation uses
the 0.2 s TF difference. Older scenes without the recorded velocity use TF too.

`adaptive_static_doppler` keeps the usual 0.3 m/s cutoff as a floor. At speed
it widens the cutoff to the root-sum-square of `0.17 × antenna speed` (about
10° of bearing and alignment uncertainty) and `0.04 s × antenna acceleration`
(residual velocity timing error). `wrap_static_doppler` checks for stationary
returns across the ±2 m/s Doppler boundary using `doppler_period:=4.0`. It
does not discard a walker solely because the walker crosses that boundary.

In deterministic synthetic patrols, six of eight scenarios had no wall alerts,
misses or ID switches with the options off: straight at 1.0, 1.5 and 2.0 m/s,
an arc with two crossing people, and turns in place at 1.0 and 1.5 rad/s. The
two dash-and-brake cases (0→1.5 m/s, one person standing then walking and one
jogging) each had six wall/furniture alerts, with no misses or ID switches.
All eight had zero wall alerts, misses and ID switches with the options on.
At 2.125 m/s, the wrap check dropped all six aliased wall returns and kept all
eight wrapped walker returns in the same cloud.

The tethered field slices lack stamped B2 velocity. Reverting any of these
three options individually at 0 or −0.06 s had no effect in the
[field audit](#score-a-change-on-every-recording); that is not a test of
direct B2 velocity. The separate `crowd_walking_raw` recording had no
controller stamp, but alignment on operator receive time let us compare
body velocity with the position derivative. Rotation into odometry improved
that agreement at the time. This recording lacks reliable per-person marks.

**Tethered-room checks:** record fast turns in place with a wall or furniture
in view, then repeat with a person walking through the view. Record short,
clear dashes that accelerate and brake within the available cable length.
Mark when each person is in view. Check for wall alerts or a replaced person
ID during turns and braking. These runs exercise changing ego velocity but
do not validate sustained fast patrol; repeat in the deployment space with
room for a 2 m/s approach.

#### Tracking and confirmation

`track_refresh_doppler:=0.24` (field default; `0.0` turns it off): two
returns within 0.6 m of a confirmed track's predicted
position can refresh it for up to 1.5 s after its last regular cluster match
if they move in the same radial direction at 0.24 m/s to just under the usual
0.3 m/s cutoff, after correcting for the B2's motion. These returns
do not move the track, feed clustering, start a new track, or delay static
hold when someone stops. With the clutter map enabled, reverting this
option reduces recent-hit `seen` at both audited offsets.

`track_refresh_doppler_weak:=0.125` (field default; `0.0` disables this
extension) admits returns down to one Doppler bin for 2.5 s after a regular
match. It requires three same-direction returns in the same 0.6 m gate
instead of two. Simply lowering the two-return threshold added a duplicate
alert in the calibration walk. The three-return rule raised `seen` from
51.17% to 54.86% at −0.06 s, from 48.98% to 53.28% at −0.08 s, from
45.04% to 48.14% at −0.04 s, and from 49.19% to 52.57% at 0 s, with no
change in alerts, extra IDs or false alerts at those offsets. It kept the
teammate and crossing alerts in `walk_toward_live` and all ten room scores.
The gain is from fresh local echoes of an established track; it does not
replace a track position measurement or recover a person with no radar echo.

Separately, after a confirmed walker slows below the usual cutoff, a compact
set of nearby returns can still locate their stop. With hardware clutter
removal off, the detector looks for a compact position over 0.8 s. With it
on, the last compact, one-bin returns can locate the stop even when the
radar hides the person before they are fully still. A detected rotor cannot
supply the stop position or resume a hold, whether the B2 is parked or
walking. Weak refreshes alone are bounded by the last regular match:
a continuing string of them cannot keep a held ID alive past the 30 s
hold plus at most 2.5 s of refresh. Reflections strong enough to form
new clusters can still interfere. Someone who slows and disappears through
a doorway can resemble a person who stopped if the radar no longer sees
what happened. In a synthetic straight walk that ended at a simulated
doorway, the detector held the person after a 0.4 m/s exit in all 32 trials
across parked and walking runs, with hardware clutter removal both off and
on. This is a known limit, not a way to confirm that the doorway is occupied.

`kf_max_jump_m` (m, default 0, off): a Kalman track without a cluster match
for over 1 s cannot claim a cluster farther than this from its prediction (its
grown covariance otherwise lets it reach several metres). At the calibrated
lag, a coasting track used to take the crossing person's returns in
`walk_toward_live`. The broad `kf_max_jump_m:=2.5` experiment addressed
that at the time but also let echoes start their own tracks. It still adds
alerts at both audited offsets, so leave it off.

`kf_tentative_jump_m:=2.5` (m, field default; `0.0` turns it off) is a narrower
Kalman jump limit. It applies to unconfirmed tracks whose last cluster was
below `new_track_min_points` and more than 1 s ago. A strong new return can
start a track without inheriting that older track's motion history. Weak
returns can still extend the old track, but a long jump cannot steal a return
right beside a well-supported held person who can resume their track.
At −0.06 s, reverting this limit loses the crossing-person check in
`walk_toward_live`.

`clutter_confirm_m:=0.25` (m, field default; `0.0` turns it off) can defer a new alert
from beyond 4.5 m while the radar is moving. It applies only when the track has
moved less than this in the map, the clutter map has repeatedly seen static
returns in or next to its cell, and its Doppler is weak or consistent with
leaked radar motion. A track with independent Doppler can still alert. This
does not change updates or static hold for already confirmed people. It
addresses the far reflector in `walk_toward_live`: reverting the gate adds
an alert and extra ID at the calibrated offset, although alert totals do
not change at 0 s.

`parked_echo_filter:=true` (default off) makes the first track starting at
least 5 m away wait for 2.5 s of track history while the B2 is parked (radar
speed below 0.05 m/s, at least 1 s after detected motion). Indoors a reflection
can appear before the actual person is in view. For the usual track
reacquisition interval after such a deferral, the parked radar can widen
`id_merge_m` to 3.2 m for weaker same-Doppler echoes, if merging is enabled.
While walking, the normal rules apply. It removes an alert in `walk_toward_live`
without losing either arrival check. A real distant person may alert later or
leave during the wait; it stays off until a labelled distant-person scene
checks this trade-off.

`radial_reacquire:=true` (field default; `false` turns it off) lets a stronger, closer return keep a
briefly coasting person's ID instead of treating the return as a duplicate
until it drifts far enough to alert again. It requires `ghost_filter`, a radar
moving at no more than 0.3 m/s, and a return within 8 degrees of the old
bearing. A nearby strong, fresh return can also resume a held ID that has
gone over 3 s without a hit, as long as there is no recent stationary return
at the old position. In the original `walk_toward` comparison, it let a
returning walker stay visible under one ID.
The brief-coast rule can prevent a repeat alert on the same walker; it
does not suppress the earlier off-angle echo in `walk_toward_cal_notwins`.
The current audit finds one fewer alert at 0 s and slightly higher `seen`
at −0.06 s with it enabled.

A hold with a still-visible stationary return at the old location can stay
separate from a new arrival. A hold anchored while the radar hides the
person also refuses distant matches. While the B2 moves, a return outside
the normal hold radius must show walking motion to take an existing held ID.
A newly confirmed walker's speed estimate can still be low, so a fresh
change in range, measured from the same radar position and larger than
ordinary range jitter, can also qualify. An echo that only hops between
azimuth bins should not qualify on that evidence alone. In a synthetic
check, 0.8 m/s walkers returning 3 m from the hold raised 11 duplicate
alerts in 96 trials, down from 17. Fixed and alternating-bin wall echoes
took no held IDs in 60 trials per variant (30 seeded and 30 jittered).

After a moving track expires, the return must be consistent with the last
heading, with more room for error after a longer gap. While the B2 moves, a
return beyond the normal hold radius must also show motion. This keeps a
wall echo from taking a walker's old ID just because it is nearby. A person
who turns or stops unseen, or walks across the radar beam without much
change in range, can get a new ID and alert instead of resuming the old
one. The rule does not suppress detection.

Before expiry (`lost_after`), a wall echo within the association gate can
still take the coasting person's ID. Extending the expired-track rule to
coasting tracks raised 21 alerts instead of 18 at 0 s, and 23 instead of
18 at +0.1 s. Most of the increase was in `crowd_walking`, where returns
that had reused an ID started separate tracks. Requiring Doppler agreement
still let most simulated wall echoes take the ID. Deferring a distant coast
match and checking the new return for a change in range prevented 138 of 144
simulated steals but raised 23 and 25 alerts at those same offsets.
Neither change is enabled.

#### People and nuisance checks

`test/test_field_scenarios.py` runs the field configuration on synthetic
walkers, with the radar parked and walking, where the echo and identity rules
could hide a real person. It covers two people walking abreast about 1 m apart,
a follower directly behind someone, a newcomer stepping in front of an occluded
walker, a slow walker beyond 5 m next to learned clutter, and a walk-stop-walk.
Three of these used to lose a person, and the detector now keeps them apart:
- Two clusters 0.8 m or more apart, each with at least 20 points and within
  1.5x of each other's strength, stay separate people.
- A walker moving alongside a person does not share their ID.
- A return at least as strong as a well-supported person (20 or more points)
  is never treated as their echo just because of where it is.
- A newcomer whose radial motion can't be the coasting walker's keeps its own
  ID.

The tests also cover the B2 turning in place and walking an arc, two people
crossing in an X (both keep their IDs), a pass at 0.7 m, four walkers around a
walking B2, and a walker approaching from 9 m who alerts shortly after
entering the 6.5 m `max_range`. The cutoff is intentional: raising it to 9 m
added spurious alerts in the original slice comparison.

Further tests cover 70 ms of pose lag while walking, speeding up and braking
with velocity estimated over 0.2 s, a walker entering at 58 degrees with fewer
and weaker returns, three to five missing radar frames, and a walker next to a
wall with a weaker mirrored echo. The people alert without extra wall or echo
alerts, and missing frames do not change the walker's ID.

Reported positions account for the age of the last four radar frames. The
filter tracks the delayed centroid; the alert and `/tracks` position is
advanced by the mean age of that blob's returns (at most 0.3 s, only
for compact blobs up to 0.8 m across). This changes only the reported position,
not who alerts or any ID. The correction brought reported positions closer
to ground truth in the original synthetic comparison. Held positions do
not drift.

Stop-and-go tests cover two people stopping together for 8 s, a newcomer
stopping 1–2 m from someone already held, a stop 0.5 m from learned clutter,
and the B2 starting to walk while tracking someone. If a walker slows down
and the radar still sees them standing in place, it holds their track and
alerts separately on a newcomer. Other tests cover a 2 s occlusion and an
arrival after someone leaves the 6.5 m range limit: someone returning near
their exit keeps their ID, while a person entering about 2.5 m to the side
gets a new alert.

While the B2 moves, a weak track cannot raise its first alert solely from old
returns being reused across consecutive radar frames. It can still alert when
fresh returns arrive.

A person who gestures without moving their feet can alert when fresh
returns show repeated back-and-forth limb motion beside a still torso, even
with only three limb returns per frame. An approaching child with 3–4 returns
at 3–4 m also alerts. A walker who sits for 10 s with a few weak, stationary
returns keeps their ID when they stand and walk again. Three people walking
0.75 m apart can look like one at first; when they peel apart, all three can
alert under separate IDs. In a 2.4 m corridor the walker stays tracked, but
wall reflections can also alert; suppressing those without a wall map could
hide a real second walker.

In synthetic tests, a curtain did not alert either parked or walking. The
rotor check looks for fast returns of both Doppler signs at a fixed spot
with little change in speed. One or two adjacent 0.125 m/s bins can look
the same for a rotor and for human limbs. Up close, the limbs can separate
sideways even when one side's range stays nearly fixed. The detector
looks for sideways separation together with a change in relative range
across clouds, so a compact vent straddling an angle-bin edge is not enough.
Tests cover a person marching in place while the B2 turns, overlapping
gestures by a close pair (not two resolved IDs), and people swinging both
arms, gesturing with one hand or swaying. A single limb normally alternates
Doppler signs rather than producing both at once.

While the B2 walks with hardware clutter removal off, the detector looks
for a rotor's paired Doppler returns and quiet housing before the clutter
filter can thin them. If a mover pulls the returns away from a rotor, the
detector discards the rotor's older hits but lets the fresh returns start a
new track in the same frame. The person still needs their own evidence to
alert. The detector can also reject a cluster shared by two independently
recognizable rotors, or a track jumping between them. It checks the last
four clouds and does not remember rotor locations. Nearby movement or
rotors split across angle-bin edges can still be unresolved. These are
synthetic checks, not measured detection rates in the field.

**B2 body and legs:** Across the three empty field slices, no returns during
148 walking frames fell in the projected front-leg region (0.34–0.85 m
forward of `base_link`, within 0.40 m of its centreline). The region had
returns in 54 of 2,823 parked frames and 23 of 546 turning frames, but no
repeatable moving leg cluster. These clouds report no usable elevation.
There was a separate, nearly centred echo about 0.9 m from the radar that
sometimes moved with the B2 in the map; the recordings do not identify its
source as the body or legs.

At pose offsets −0.06 s and 0 s, no tentative or confirmed replay track in
the empty slices was born within 1 m of the B2. A historical empty-slice
alert at 1.26 m stayed fixed in the map while the B2 moved about 1 m.
Removing the projected leg-region returns in an offline comparison stopped
one clutter cell from reaching the learning threshold in the turning slice,
removed no empty-scene alerts, and delayed the close teammate's alert by
one radar frame. No body exclusion is enabled or recommended for this
mount and profile; repeat the check if either changes.

#### Doppler wrap check

A jogger with 2.75 m/s of radar-relative speed exceeds the radar's Doppler
range. Their Doppler wraps and reports motion in the opposite direction, and
with `doppler_period:=0.0` the Doppler check then blocks the alert.
`doppler_period:=4.0` (field default) lets confirmation account for one wrap
when the track's observed motion supports it. A contradictory young track
can wait for a fresh observation over a 0.5 s baseline, but cannot confirm
on reused returns or while motion compensation is unavailable. The speed
check uses the age of the accumulated returns to avoid mistaking centroid lag
for a wrap. The period is twice the 2 m/s maximum unambiguous radial speed
of `profile_dense2_32_nomobf.cfg` (32 bins at about 0.125 m/s each). Switching
it off had no effect in the audited field and room recordings.
Change it together with the radar profile, or set `0.0` for a profile whose
Doppler period is unknown.

`fresh_confirm:=true` is opt-in. It requires fresh returns for the same track
in at least 3 of the last 6 radar frames before confirming it. The detector
still uses the last 4 frames to estimate position. Compare against the default
with `score_field.py --sweep fresh_confirm=false,true`.

Two separate Doppler experiments are off by default. `frame_doppler_comp:=true`
makes clustering and the Doppler confirmation check use each frame's corrected
radial speed. `doppler_assoc_weight:=1.0` adds a soft Doppler cost to Kalman
matching without changing the position gate. It uses corrected Doppler even
when clustering still uses raw Doppler. Try either on replay with `--set`;
without a usable ego velocity, the affected matching falls back to position.

`kf_doppler_update:=0.3` (off by default; needs `tracker=kalman` and a known
radar velocity) also feeds each matched cluster's ego-compensated mean Doppler
to the Kalman filter, with that std in m/s, as a measurement of the track's
velocity along the radar ray (the nearest `doppler_period` alias to the
prediction). It applies only to confirmed, moving tracks, so tentative tracks
keep their independent motion evidence for the echo and ghost checks. On the
synthetic scenarios (10 seeds, 2258 samples) it cuts the mean velocity error
from 0.131 to 0.078 m/s (0.27 to 0.10 m/s for a walker approaching or
receding), the reported-position error from 0.064 to 0.036 m, and the time to
reach 0.3 m/s velocity error after the alert from 0.27 to 0.14 s. The heading
of crossing and tangential walkers is worse for the first frames (the radial
speed is known, the cross-range speed is not yet). On the 2026-12-11 slices it
adds alerts at both audited offsets. In the original test it also lost the
crossing person with a −6° mount yaw perturbation and worsened the position
at which a stopped person was held. Keep it off; try it on replay with
`--set kf_doppler_update=0.3`.

`report_doppler_sigma:=0.5` (off by default; needs `tracker=kalman` and a known
radar velocity) is the report-only version of that idea. Every track carries a
shadow copy of its Kalman filter that also takes each matched cluster's
ego-compensated mean Doppler as a measurement of its speed along its own heading
(the Doppler divided by the cosine to the ray, skipped across the ray or against
the heading, so the heading is not bent toward the ray), with that std in m/s.
Once it has taken one, a moving track reports the shadow's position; the main
filter, and so every alert, ID and track life, never reads the shadow, and a held
track reports its position as before. Against return-age correction alone,
it cut mean XY error from 0.064 to 0.037 m on the fine-angle synthetic
scenarios (10 seeds, 2,258 samples), without changing which IDs alerted.
But it reported farther from the interpolated radar path in the field
recordings, and it worsened p90 XY error from 0.79 to 0.84 m in the
synthetic occlusion with 15° bins. It stays off. An interpolated radar path
is not truth; use timed, measured waypoints to evaluate this setting on
replay with `--set report_doppler_sigma=0.5`.

#### Clutter and ID merging

`clutter_map_hits:=15` (field default; `0.0` turns it off) learns a clutter map
from returns the
static filter drops away from confirmed or recently lost people. While the B2
walks, it drops "moving" returns in cells with enough decaying static evidence,
such as furniture whose Doppler turns noisy. It keeps returns within 0.8 m of
a confirmed or recently lost track, or within 1.4 m of a confirmed track that
matched a cluster in the last 0.25 s. A slow-return refresh does not extend
the wider protection. Reverting the map in the current audit adds alerts and
reduces recent-hit `seen` without changing the arrival checks. Coverage is
higher without the map, but it also credits tracks held without any recent
return. Recheck on labelled scenes with known people.

`kf_meas_angle_deg` (default 0, off) makes the Kalman measurement noise
anisotropic: `kf_meas` along the line of sight and
`max(kf_meas, range * radians(kf_meas_angle_deg))` across it, used in both the
gate and the update. Far walkers then tolerate the sideways centroid jitter that
the 15 degree azimuth resolution causes. Try it with
`score_field.py --sweep kf_meas_angle_deg=0,3,5,8`.

`ghost_doppler_match` (m/s, default 0, off) lets `ghost_filter` also defer
a weaker track at another bearing when its mean radial velocity, corrected
for the B2's motion, matches the same confirmed person twice within 0.8 s.
It covers echoes up to 1.8 m different in range when the two tracks are
within 2.4 m of each other and leaves the existing point-count rules in place.
It needs a known B2 velocity. Try it with
`score_field.py --sweep ghost_doppler_match=0,0.1,0.15,0.25`.

`id_merge_m:=2.5` (field default; `id_merge_m:=0.0` turns it off) lets a
weaker track reuse the ID of an already tracked person instead of raising a
second alert. They must move in
the same radial direction with closely matching corrected Doppler in at least
`id_merge_hits` updates (default 3) out of the last 8, and the existing person
must be within the set distance and have at least 1.5 times as many returns.
`id_merge_strength` overrides that ratio; 0 keeps 1.5.
Both tracks can keep following their returns, but only one position per ID is
published. Reverting ID merging in the current audit adds alerts and
extra IDs at both offsets without changing the two arrival checks or room
counts. Compare with `score_field.py --sweep id_merge_m=0,2.5`.

Two settings handle echoes that are too strong for the point-count filter.
`ghost_behind_doppler:=0.45` (default off) lets `ghost_filter` defer a return
0.5–3 m farther away and within 3° of a confirmed person after three matching
updates. `id_merge_angle_doppler:=0.25` lets returns within 0.6 m of the same
range but 20–45° apart share a person's ID after six matching updates, even
when the new return is stronger. Both require known radar motion and matching
ground Doppler (the setting is the tolerance in m/s). The behind rule removed
an alert at the time, before the clutter map, `clutter_confirm_m` and
`radial_reacquire` were enabled. Neither experiment improves the current
audit. Leave both off: they could hide a follower or two people walking
abreast at the same speed. Replay the angle experiment with:

```bash
python3 src/rigsa_alpha/tools/score_field.py --set id_merge_angle_doppler=0.25 \
    --set id_merge_strength=1.4
```

### Known limits

- **A person who never moves in view** may not start an alert, whether
  the B2 is parked or walking. This is different from holding the track of
  someone who walks into view and then stops.
- **Slow walkers while the B2 walks** may not alert if their radar motion
  stays below the cutoff. The parked slow-walking check does not apply.
- **Oscillating fans** can alert like a gesture. The synthetic fan alerted
  in all 30 seeded and all 30 jittered trials, both parked and walking.
  At the alert, the last four clouds never contained three frames with
  both fast Doppler signs. The fixture emits one dominant blade glint that
  wraps in Doppler beside a quiet stand, not the broad, roughly symmetric
  blade spectrum a real fan can produce. In a separate 15°-bin probe, a
  brisk one-hand gesture reached the same apparent speeds near the Doppler
  wrap, and the two targets overlapped in range spread, point strength and
  count. A quiet stand looks like a torso; parked hardware clutter removal
  can hide either. Waiting for the fan's full 10 s sweep would be much
  slower than the alerts. A fan veto based on these cues could suppress a
  person, especially beside a fan in the same angle bin.
- **Ventilation rotors** can alert if only one side is visible, the housing
  is indistinct, or nearby motion or coarse angle bins prevent separation.
  A person moving in place can also be missed if a quiet torso and two narrow,
  opposing Doppler bands look just like a compact rotor. The field recordings
  do not label active fans or vents. Record the fan alone and again with
  a person moving beside it before tuning a veto.
- **A swinging door** can alert like a short walk followed by a stop, even
  with the B2 parked.
- **Corridor wall echoes** can raise extra alerts, even when the actual
  walker stays tracked.
- **A jogger with wrapped Doppler** can be missed if `doppler_period` is
  disabled. Use the period for the radar profile in use (4.0 m/s for the
  field profile).
- **Automatic hardware clutter removal** has not been verified on the
  mounted B2. The room recordings had it on throughout; the B2 recordings
  had it off throughout. Follow the [live field check](#field-check-verify-live-ti-cli-switching)
  before relying on switching.

### Replay walking recordings

Record every field run on the operator side, then replay it offline through
the same detector and field tuning as `real_b2.launch.py`, with the
recording's own TF:

```bash
scripts/b2 rec walk                    # use this or the panel, not both
# With the CLI recorder, mark the scene and run scripts/b2 stop-rec when done.
python3 src/rigsa_alpha/tools/replay_walk.py ~/rigsa_bags/*_walk --expect 1 \
  --pose-offset=-0.06 --svg walk.svg
python3 src/rigsa_alpha/tools/replay_walk.py ~/rigsa_bags/*_walk --expect 1 --pose-offset=-0.06 \
  --sweep static_doppler=0,0.15,0.2,0.3 --sweep reacquire_m=1.5,3.0 --csv runs.csv
python3 src/rigsa_alpha/tools/replay_walk.py ~/rigsa_bags/*_walk --expect 1 \
  --set parked_slow_mover=false
```

Each run prints its alerts, confirmed tracks, and *still tracks* (confirmed
but never moved more than 0.6 m in 3 s or more: likely furniture or walls), and
marks runs whose alert count differs from `--expect` (people who walked in the
recording). `--set key=value` overrides any detector parameter; `--sweep`
tries every combination; `--pose-offset S` looks the pose up S seconds later
(negative: earlier) to probe radar/pose timing; `--svg` maps the robot path,
track paths and alerts of the first run. Pass the calibrated offset explicitly
on replay; `--pose-offset` defaults to 0 s, unlike the live launch. A person
walking across the radar's view can briefly disappear from the returns used
for tracking. An existing track can hold its place and reuse its ID when
returns resume. For new alerts on slow sideways walkers, see
[slow people while parked](#slow-people-while-parked) and
[slow people while the B2 walks](#slow-people-while-the-b2-walks).

### Score a change on every recording

Before shipping a detector or tuning change, score it on all scored field
recordings and the room recordings at once:

```bash
python3 src/rigsa_alpha/tools/score_field.py --pose-offset=-0.06 --csv before.csv
python3 src/rigsa_alpha/tools/score_field.py --pose-offset=-0.06 --set doppler_check_m=0 \
  --baseline before.csv
python3 src/rigsa_alpha/tools/score_field.py --sweep lost_after=2,4,6 --pose-offset=-0.06,0
```

By default this reads `~/rigsa_bags/slices` and the repo's `bags/`. Per field
recording it shows alerts against its people, false alerts, extra IDs,
coverage, seen, ghost frames and still tracks. Coverage counts all confirmed
tracks, including held tracks with no recent radar return. Seen measures the
same coverage but only counts confirmed tracks that got a radar hit in the
last 0.5 s. `--baseline` shows changed values with the earlier value in brackets
(`-` if the earlier CSV has no value). For room recordings, the table compares
alerts against the number of people. A sweep prints one summary line per
combination. A recording made with the wrong mount gets the
right one from `mount: "x y z yaw pitch roll"` in its `truth.yaml` (also read by
`replay_walk.py`). The field defaults give one alert per person in all 10
room recordings; check that a field improvement doesn't regress those counts.

Current replay of the eight 2026-12-11 field slices (12 labelled people).
Coverage is shown for the live default and the zero-offset comparison.

| Pose offset | Alerts | False alerts | Extra IDs | Recent returns (`seen`) |
| --- | ---: | ---: | ---: | ---: |
| −0.10 s | 21 | 2 | +2 | 54% |
| −0.08 s | 19 | 2 | +1 | 53% |
| −0.06 s | 18 | 2 | +1 | 55% |
| −0.04 s | 18 | 2 | +1 | 48% |
| 0 s | 18 | 2 | +1 | 53% |
| +0.10 s | 18 | 2 | +2 | 53% |

At −0.06 s coverage is 78%; at 0 s it is 88%.

The higher coverage at 0 s does not establish better tracking: coverage
counts held tracks, and only `walk_toward_live` supplies person checks
(two marked arrival windows, both matched at 0 and −0.06 s).
In the audit, `parked_echo_filter` is flagged **try promoting** at both
offsets, not enabled: these slices don't check the risk to distant people.

The alerts at 35.9 s in `empty_walk` and 60.2 s in `turning` look like
unlabelled passers-by, but that is unconfirmed. The labels are unchanged,
so both still count as false alerts. Keep the reflection at 16.5 s in
`walk_toward_live` in the comparison when tuning: check that a change still
finds both marked arrivals rather than just removing an alert. The +0.10 s
replay also raised a clutter alert at 86.8 s with no fresh radar points.

### Mark what really happened

Alert counts alone can hide a false alert plus a missed person. While
recording, mark the moment something happens: `scripts/b2_session.sh mark
<line>` in a session, or run `tools/scene_mark.py` in a third terminal with the
same environment as the launch and type the line:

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

### Next field session: recordings to make

Choose the scenes from **Recording → Scene preset**. The dropdown and the
[printable preset list](../src/rigsa_alpha/rigsa_alpha/field_recording.py) use
the same plan. To print it with the options each scene checks:

```bash
python3 src/rigsa_alpha/rigsa_alpha/field_recording.py presets
```

Start and end with **people 0** when the view is empty; mark count changes as
people enter or leave. For identity checks, premeasure waypoints relative to
the B2's starting pose (x ahead, y left, metres). As a person passes one, add
the note `person NAME X Y`. Mark a few waypoints per person during their
first pass, where you expect the alert; reuse the same name within the bag.
Correct missed marks in `truth.yaml`, for example
`marks: [{t: 12.4, label: person alice 5 1}]`. Include confirmed passers-by
with the times they entered and left the view, even in a planned empty scene.
Check that `people` reflects the number of distinct people in the bag.
Record what people actually did, not what the dashboard detected.

While parked, record slow approaches, sideways passes, shuffling, and
people fidgeting without moving their feet. For the optional hardware
comparison, use the [clutter removal field check](#field-check-verify-live-ti-cli-switching)
and note whether removal was off or confirmed on during each pass.

Put the labelled bags under one folder and run:

```bash
python3 src/rigsa_alpha/tools/audit_options.py --slices ~/rigsa_bags/next_field --csv audit.csv
```

Each pose table (default `0,-0.06` s; change with `--pose-offset=...`) shows
one reverted default or enabled experiment per row. Deltas are variant minus
defaults; coverage and seen are in percentage points. A `-` person flag
means lost with the variant, `+` means gained. Named checks require a distinct
alert ID within 3 s and 1.5 m of a waypoint. Without names, the audit uses
alerts within 10 s of each new peak in the marked people count after the
initial count, ending at the next count change. This is a timing proxy, not
proof of identity. No marks means no person check; read the match count
before trusting a blank flag.

For defaults, the verdict prioritizes losses and room regressions, then
gains, fewer false alerts, avoiding a seen loss of 5 pp or more, fewer extra
IDs or alerts, then higher seen or coverage. An opt-in is worth trying only
with a matched baseline person, no losses, all
10 rooms correct, fewer alerts and no increase in extra IDs or false alerts.
**Default helps** favours the current value; **default hurts** favours the
reverted value on that replay only. **Keep off** means an opt-in failed
that gate. **No effect** means the reverted default tied on the measured
checks. Read both offsets before changing a setting. For `report_doppler_sigma`,
which changes positions but not detection, also compare reported positions
against the timed, measured waypoints.

### Check each recording on the spot

Right after each scene, select the bag in **Past recordings** and click
**Check bag**, before people leave. Without the panel, run
`python3 src/rigsa_alpha/tools/check_bag.py <bag> --expect 1` (substitute the
actual number of people).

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
python3 src/rigsa_alpha/tools/calibrate_mount.py ~/rigsa_bags/*_walk_empty --svg walls.svg
```

Best on "B2 walks, nobody around" with a few turns. It prints the suggested
`RADAR_MOUNT`, the `--pose-offset` for `replay_walk.py`, and for each value the
range scoring within 1 % of the best; "not constrained here" means this
recording can't tell (straight walking can't fix x/y). `walls.svg` shows the
accumulated static returns with the bag mount and the calibrated one. On a
synthetic recording (true yaw 4°, pitch 8°, pose 0.1 s late) it returns 4.1°,
7.9°, -0.10 s; x/y only within ~5 cm. The mount starts from the `mount:` of
the bag's `truth.yaml` when present (as in `replay_walk.py`), so recordings made
before the upside-down mount was found calibrate from the right roll. The wall
map may only pick mounts whose Doppler residual stays within 1.5x of the
Doppler fit: turning in place, it otherwise moves the radar onto the turn axis
where nothing moves. On the 2026-12-11 recordings (`turning`, `empty_walk`,
`walk_toward_live`, `crowd_walking`) the pose lags the radar by 0.06-0.08 s.
`real_b2.launch.py` defaults to `pose_offset_s:=-0.06`, measured on
those recordings. The turning map was sharper at the calibrated lag; see the
[current slice scores](#score-a-change-on-every-recording) for the effect on
detection. After changing the network path or B2 telemetry source, repeat
the calibration and pass its value, for example if it prints
`replay with: --pose-offset -0.08`:

```bash
ros2 launch rigsa_alpha real_b2.launch.py pose_offset_s:=-0.08
```

For `b2_session.sh`, pass `DASH_ARGS="pose_offset_s:=-0.08"`. A negative
offset looks up both the pose and the B2's motion earlier, without changing
the timestamps of alerts or tracks. `pose_offset_s:=0.0` disables the correction.

## 1. Set up the field network

The numbered sections below are the alternative **direct DDS** procedure
for networks that allow bidirectional UDP. On RIGSA's restricted `pc4`
account, use the [remote read procedure](#remote-read-through-rigsa) instead.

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
profile="$PWD/src/rigsa_alpha/radar_cfg/profile_dense2_32_nomobf.cfg"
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
