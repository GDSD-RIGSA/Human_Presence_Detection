#!/bin/bash
# pc4 (RIGSA .164, Ubuntu 20.04 / Foxy): run the TI AWR1443 radar and publish /radar/live_points on the
# sensor-mirror domain 42 over lo with CycloneDDS, where RIGSA's lectura-remota bridge can read it
# (once RIGSA allows rt/radar/live_points). The operator side is scripts/run_remote_b2.sh.
#   scripts/run_pc4_radar.sh            run until Ctrl+C
#   scripts/run_pc4_radar.sh --check    check mode, DDS, serial ports, profile and Python deps; start nothing
# Without the repo on pc4:  ssh <pc4> 'bash -s -- --check' < scripts/run_pc4_radar.sh
#
# Touches only the radar's serial ports; auto also reads the local SportModeState mirror. No motion
# commands. Refuses to run unless ~/sdk/entorno.sh selects RIGSA's read-only mirror (domain 42 on lo),
# or, with RADAR_ALLOW_IN_TEST=1,
# an in-person test for this account (the radar still uses only 42 on lo, never domain 0 or eth0).
# CycloneDDS, not Fast DDS: Foxy's Fast DDS on 42 fails next to the mirror (bad_alloc, no discovery).
# The DDS file is written on every start. Managed runs keep it outside /run/user/<uid>, which
# pc4 empties when the last SSH session ends.
# Settings (environment): PC4_REPO, RADAR_CFG (radar_cfg/profile_dense2_32_nomobf.cfg, the field
# profile), CLUTTER_REMOVAL (false/true/auto, default false), RADAR_ALLOW_IN_TEST (0).
# In auto: optional UNITREE_SETUP (native Foxy Unitree overlay), RADAR_MOTION_TOPIC (/sportmodestate).
set -o pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]:-.}")/.." 2>/dev/null && pwd)"
if [ -z "${PC4_REPO:-}" ]; then
    if [ -d "$here/src/rigsa_alpha/rigsa_alpha" ]; then PC4_REPO=$here; else PC4_REPO=$HOME/Human_Presence_Detection; fi
fi
: "${RADAR_CFG:=$PC4_REPO/src/rigsa_alpha/radar_cfg/profile_dense2_32_nomobf.cfg}"
: "${CLUTTER_REMOVAL:=false}"
: "${RADAR_MOTION_TOPIC:=/sportmodestate}"
DOMAIN=42
DEPS=$HOME/.local/rigsa-foxy-deps

die() { echo "ERROR: $*" >&2; exit 1; }
say() { echo "[pc4-radar] $*"; }
CHECK=0
MANAGED=$HOME/.local/state/rigsa-pc4-radar
ACTION=${1:-}
read_pid() { read -r pid birth since 2>/dev/null < "$MANAGED/radar.pid"; }
read_proc() {
    local stat
    read -r stat 2>/dev/null < "/proc/$1/stat" || return 1
    read -r -a proc <<< "${stat##*) }"
}
alive() {
    read_pid && read_proc "$pid" && [ "${proc[19]}" = "$birth" ] && [[ "${proc[0]}" != [ZXx] ]]
}

# RIGSA mode: the mirror (42 on lo), or an explicitly authorized test for THIS account.
# Even in a test the radar stays on 42/lo. The status probe and all start paths use this guard.
guard() {
    # </dev/null: over `ssh ... bash -s` this script itself arrives on stdin and must not be read by entorno.sh
    mode=$( source "$HOME/sdk/entorno.sh" >/dev/null 2>&1 </dev/null && echo "$B2_DOMINIO $B2_INTERFAZ" )
    if [ "$mode" = "42 lo" ]; then
        guard_msg="RIGSA mirror, domain 42 on lo"
    elif [ "$mode" = "0 eth0" ] && [ "$(cat /run/b2-canal-real 2>/dev/null)" = "$(id -un)" ] &&
         [ "${RADAR_ALLOW_IN_TEST:-0}" = 1 ]; then
        guard_msg="RIGSA in-person test for $(id -un); RADAR_ALLOW_IN_TEST=1, radar stays on 42/lo"
    elif [ "$mode" = "0 eth0" ]; then
        guard_msg="RIGSA in-person test (0 eth0): set RADAR_ALLOW_IN_TEST=1 only if RIGSA agreed (radar stays on 42/lo)"
        return 1
    else
        guard_msg="RIGSA mode is '${mode:-unknown}', not the mirror (42 lo): ask RIGSA; do not run"
        return 1
    fi
}

case "$ACTION" in
    '') ;;
    --check) CHECK=1 ;;
    --managed-status)
        printf 'B2_PC4\tclock\t%s\n' "$(date +%s)"
        if guard; then
            printf 'B2_PC4\tguard-ok\t%s\n' "$guard_msg"
        else
            printf 'B2_PC4\tguard-fail\t%s\n' "$guard_msg"
        fi
        if alive; then
            printf 'B2_PC4\tradar-running\t%s\n' "$since"
        else
            printf 'B2_PC4\tradar-stopped\t%s\n' "$(tail -n 1 "$MANAGED/radar.log" 2>/dev/null)"
        fi
        exit 0 ;;
    --managed-logs) tail -n 80 "$MANAGED/radar.log"; exit $? ;;
    --managed-start|--managed-stop)
        umask 077
        mkdir -p "$MANAGED" && exec 9> "$MANAGED/lock" && flock -x 9 || die "cannot lock managed radar"
        ;;
    -h|--help) sed -n '2,18p' "$0" 2>/dev/null || true; exit 0 ;;
    *) die "unknown option '$1'" ;;
esac
if [ "$ACTION" = --managed-stop ]; then
    for sig in INT TERM KILL; do
        alive || break
        kill -s "$sig" -- "-$pid" 2>/dev/null
        case "$sig" in INT) attempts=40 ;; TERM) attempts=12 ;; KILL) attempts=4 ;; esac
        for ((i=0; i<attempts; i++)); do
            alive || break 2
            sleep 0.25
        done
    done
    alive && die "managed radar did not stop"
    rm -f -- "$MANAGED/radar.pid" "$MANAGED/dds.xml"
    say "managed radar stopped"
    exit 0
fi

case "$CLUTTER_REMOVAL" in
    false|true|auto) ;;
    *) die "CLUTTER_REMOVAL must be false, true or auto" ;;
esac
problems=0
ok() { say "ok   $*"; }
bad() { say "FAIL $*"; problems=$((problems + 1)); }
guard || die "$guard_msg"
ok "$guard_msg"
if [ "$ACTION" = --managed-start ] && alive; then
    say "managed radar already running; use scripts/b2 restart radar to apply changes"
    exit 0
fi
if [ "$mode" = "0 eth0" ] && [ "$CHECK" = 0 ]; then
    logger -t rigsa-pc4-radar "radar started during in-person test with RADAR_ALLOW_IN_TEST=1 (42/lo only)" 2>/dev/null || true
fi

# 2. ROS 2 Foxy with CycloneDDS, repo, profile, Python deps.
[ -f /opt/ros/foxy/setup.bash ] && ok "ROS 2 Foxy" || bad "ROS 2 Foxy not found"
[ -f /opt/ros/foxy/lib/librmw_cyclonedds_cpp.so ] && ok "rmw_cyclonedds_cpp" || bad "ros-foxy-rmw-cyclonedds-cpp missing"
[ -f "$PC4_REPO/src/rigsa_alpha/rigsa_alpha/radar_driver_node.py" ] && ok "radar driver in $PC4_REPO" ||
    bad "radar_driver_node.py not found under PC4_REPO=$PC4_REPO"
[ -r "$RADAR_CFG" ] && ok "radar profile $RADAR_CFG" || bad "radar profile not readable: $RADAR_CFG"
if PYTHONPATH="$DEPS${PYTHONPATH:+:$PYTHONPATH}" python3 -c 'import numpy, serial' 2>/dev/null; then
    ok "Python numpy + pyserial"
else
    bad "numpy/pyserial not importable (expected pyserial in $DEPS)"
fi

# 3. XDS110 serial ports (RIGSA's udev rule gives them to b2-estudiantes).
shopt -s nullglob
cli=(/dev/serial/by-id/*XDS110*-if00)
data=(/dev/serial/by-id/*XDS110*-if03)
shopt -u nullglob
if [ ${#cli[@]} -ne 1 ] || [ ${#data[@]} -ne 1 ]; then
    bad "XDS110 serial ports: found ${#cli[@]} config + ${#data[@]} data (need exactly 1 each; radar plugged in?)"
elif [ ! -r "${cli[0]}" ] || [ ! -w "${cli[0]}" ] || [ ! -r "${data[0]}" ] || [ ! -w "${data[0]}" ]; then
    bad "no read/write access to ${cli[0]} / ${data[0]} (RIGSA udev rule 90-b2-radar.rules)"
else
    ok "XDS110 ports ${cli[0]##*/} + ${data[0]##*/}"
fi
if pgrep -u "$(id -u)" -f 'rigsa_alpha.radar_driver_node' >/dev/null; then
    bad "a radar_driver_node of this account is already running (stop it first)"
fi

# 4. DDS file, written fresh; Foxy's CycloneDDS 0.7 needs NetworkInterfaceAddress (not <Interfaces>).
if [ "$ACTION" = --managed-start ]; then
    [ "$problems" -eq 0 ] || die "$problems problem(s) above; nothing started"
    XML=$MANAGED/dds.xml
else
    XML=$(mktemp "${XDG_RUNTIME_DIR:-/tmp}/rigsa_pc4_radar_XXXXXX.xml") || die "cannot write the DDS file"
    trap 'rm -f "$XML"' EXIT
fi
cat > "$XML" <<'EOF' || die "cannot write $XML"
<?xml version="1.0" encoding="UTF-8" ?>
<CycloneDDS>
  <Domain id="any">
    <General>
      <NetworkInterfaceAddress>127.0.0.1</NetworkInterfaceAddress>
      <AllowMulticast>false</AllowMulticast>
    </General>
    <Discovery>
      <ParticipantIndex>auto</ParticipantIndex>
      <MaxAutoParticipantIndex>100</MaxAutoParticipantIndex>
      <Peers><Peer address="localhost"/></Peers>
    </Discovery>
  </Domain>
</CycloneDDS>
EOF
ros_env() {
    unset CYCLONEDDS_URI RMW_IMPLEMENTATION ROS_DOMAIN_ID FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
    source /opt/ros/foxy/setup.bash || return 1
    if [ "$CLUTTER_REMOVAL" = auto ] && [ -n "${UNITREE_SETUP:-}" ]; then
        source "$UNITREE_SETUP" >&2 || say "WARN could not source UNITREE_SETUP=$UNITREE_SETUP" >&2
    fi
    # Keep the configured mirror even if the native Unitree overlay sets its own DDS options.
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=$DOMAIN ROS_LOCALHOST_ONLY=0 CYCLONEDDS_URI="file://$XML"
    export PYTHONPATH="$PC4_REPO/src/rigsa_alpha:$DEPS${PYTHONPATH:+:$PYTHONPATH}"
}

if [ "$CHECK" = 1 ]; then
    topics=$( ros_env && timeout 10s ros2 topic list --no-daemon 2>/dev/null )
    if grep -qE '^/(lf/)?(sportmodestate|lowstate)$' <<< "$topics"; then
        ok "CycloneDDS on $DOMAIN/lo sees the mirror"
    else
        bad "CycloneDDS on $DOMAIN/lo does not see the mirror (window open? b2-espejo running?)"
    fi
    if [ "$CLUTTER_REMOVAL" = auto ]; then
        if ! ( ros_env && python3 -c 'from rclpy.type_support import check_for_type_support
from unitree_go.msg import SportModeState
check_for_type_support(SportModeState)' ) >/dev/null 2>&1; then
            say "WARN Unitree SportModeState unavailable; auto will stay off (set UNITREE_SETUP to its Foxy overlay)"
        elif ! grep -Fxq -- "$RADAR_MOTION_TOPIC" <<< "$topics"; then
            say "WARN $RADAR_MOTION_TOPIC not discovered; auto will stay off without fresh motion data"
        else
            ok "auto motion topic $RADAR_MOTION_TOPIC and Unitree message type"
        fi
    fi
    [ $problems -eq 0 ] && { say "ready"; exit 0; }
    die "$problems problem(s)"
fi
[ $problems -eq 0 ] || die "$problems problem(s) above; nothing started"

run_driver() {
    ros_env && cd "$PC4_REPO" &&
        PYTHONDONTWRITEBYTECODE=1 exec python3 -m rigsa_alpha.radar_driver_node --ros-args \
        -p radar_cfg:="$RADAR_CFG" -p cli_port:="${cli[0]}" -p data_port:="${data[0]}" \
        -p clutter_removal:="$CLUTTER_REMOVAL" -p motion_topic:="$RADAR_MOTION_TOPIC" \
        -r /radar/points:=/radar/live_points
}

say "starting radar on domain $DOMAIN (lo, CycloneDDS) -> /radar/live_points"
say "clutter removal: $CLUTTER_REMOVAL; local DDS config: file://$XML"
if [ "$ACTION" = --managed-start ]; then
    # Give the driver its own process group, preserve SIGINT, and close the SSH pipes and lock.
    set -m
    ( trap '' HUP; run_driver ) </dev/null > "$MANAGED/radar.log" 2>&1 9>&- &
    pid=$!
    read_proc "$pid" || die "radar exited at launch"
    printf '%s %s %s\n' "$pid" "${proc[19]}" "$(date +%s)" > "$MANAGED/radar.pid.tmp" &&
        mv -f -- "$MANAGED/radar.pid.tmp" "$MANAGED/radar.pid" || die "cannot record radar PID"
    disown "$pid"
    sleep 0.25
    alive || { tail -n 12 "$MANAGED/radar.log" >&2; die "radar exited at launch"; }
    say "managed radar started (PID $pid)"
    exit 0
fi
say "Ctrl+C stops the foreground radar"
( run_driver )
rc=$?
say "radar driver exited ($rc). Confirm onsite that the radar stopped."
exit $rc
