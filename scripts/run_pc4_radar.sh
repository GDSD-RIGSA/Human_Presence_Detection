#!/bin/bash
# pc4 (RIGSA .164, Ubuntu 20.04 / Foxy): run the TI AWR1443 radar and publish /radar/live_points on the
# sensor-mirror domain 42 over lo with CycloneDDS, where RIGSA's lectura-remota bridge can read it
# (once RIGSA allows rt/radar/live_points). The operator side is scripts/run_remote_b2.sh.
#   scripts/run_pc4_radar.sh            run until Ctrl+C
#   scripts/run_pc4_radar.sh --check    check mode, DDS, serial ports, profile and Python deps; start nothing
# Without the repo on pc4:  ssh <pc4> 'bash -s -- --check' < scripts/run_pc4_radar.sh
#
# Touches only the radar's serial ports. No robot topics, SDK or motion. Refuses to run unless
# ~/sdk/entorno.sh selects RIGSA's read-only mirror (domain 42 on lo), or, with RADAR_ALLOW_IN_TEST=1,
# an in-person test for this account (the radar still uses only 42 on lo, never domain 0 or eth0).
# CycloneDDS, not Fast DDS: Foxy's Fast DDS on 42 fails next to the mirror (bad_alloc, no discovery).
# The DDS file is written on every start: pc4 empties /run/user/<uid> when the last session ends.
# Settings (environment): PC4_REPO, RADAR_CFG, CLUTTER_REMOVAL (false), RADAR_ALLOW_IN_TEST (0).
set -o pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]:-.}")/.." 2>/dev/null && pwd)"
if [ -z "${PC4_REPO:-}" ]; then
    if [ -d "$here/src/rigsa_alpha/rigsa_alpha" ]; then PC4_REPO=$here; else PC4_REPO=$HOME/Human_Presence_Detection; fi
fi
: "${RADAR_CFG:=$PC4_REPO/src/rigsa_alpha/radar_cfg/profile_test.cfg}"
: "${CLUTTER_REMOVAL:=false}"
DOMAIN=42
DEPS=$HOME/.local/rigsa-foxy-deps

die() { echo "ERROR: $*" >&2; exit 1; }
say() { echo "[pc4-radar] $*"; }
CHECK=0
case "${1:-}" in
    '') ;;
    --check) CHECK=1 ;;
    -h|--help) sed -n '2,15p' "$0" 2>/dev/null || true; exit 0 ;;
    *) die "unknown option '$1'" ;;
esac

problems=0
ok() { say "ok   $*"; }
bad() { say "FAIL $*"; problems=$((problems + 1)); }

# 1. RIGSA mode: the read-only mirror (42 on lo). During an in-person test for THIS account
#    (entorno.sh: 0 eth0, /run/b2-canal-real = our user), only with RADAR_ALLOW_IN_TEST=1. The radar
#    still publishes only on domain 42 over lo (corte.nft allows 17900-18149 on lo in a test); it never
#    uses domain 0 or eth0. Any other mode is refused.
mode=$( source "$HOME/sdk/entorno.sh" >/dev/null 2>&1 && echo "$B2_DOMINIO $B2_INTERFAZ" )
if [ "$mode" = "42 lo" ]; then
    ok "RIGSA mode: mirror, domain 42 on lo"
elif [ "$mode" = "0 eth0" ] && [ "$(cat /run/b2-canal-real 2>/dev/null)" = "$(id -un)" ] &&
     [ "${RADAR_ALLOW_IN_TEST:-0}" = 1 ]; then
    ok "RIGSA mode: in-person test (0 eth0) for $(id -un); RADAR_ALLOW_IN_TEST=1: radar stays on 42/lo"
    logger -t rigsa-pc4-radar "radar started during in-person test with RADAR_ALLOW_IN_TEST=1 (42/lo only)" 2>/dev/null || true
elif [ "$mode" = "0 eth0" ]; then
    die "RIGSA in-person test (0 eth0): set RADAR_ALLOW_IN_TEST=1 only if RIGSA agreed (radar stays on 42/lo)"
else
    die "RIGSA mode is '${mode:-unknown}', not the mirror (42 lo): ask RIGSA; do not run"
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
XML=$(mktemp "${XDG_RUNTIME_DIR:-/tmp}/rigsa_pc4_radar_XXXXXX.xml") || die "cannot write the DDS file"
trap 'rm -f "$XML"' EXIT
cat > "$XML" <<'EOF'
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
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=$DOMAIN ROS_LOCALHOST_ONLY=0 CYCLONEDDS_URI="file://$XML"
    export PYTHONPATH="$PC4_REPO/src/rigsa_alpha:$DEPS${PYTHONPATH:+:$PYTHONPATH}"
}

if [ "$CHECK" = 1 ]; then
    n=$( ros_env && timeout 10s ros2 topic list --no-daemon 2>/dev/null | grep -c -E '^/(sportmodestate|lowstate)$' )
    [ "${n:-0}" -ge 1 ] && ok "CycloneDDS on $DOMAIN/lo sees the mirror" ||
        bad "CycloneDDS on $DOMAIN/lo does not see the mirror (window open? b2-espejo running?)"
    [ $problems -eq 0 ] && { say "ready"; exit 0; }
    die "$problems problem(s)"
fi
[ $problems -eq 0 ] || die "$problems problem(s) above; nothing started"

say "starting radar on domain $DOMAIN (lo, CycloneDDS) -> /radar/live_points; Ctrl+C stops it"
( ros_env && cd "$PC4_REPO" && PYTHONDONTWRITEBYTECODE=1 exec python3 -m rigsa_alpha.radar_driver_node --ros-args \
    -p radar_cfg:="$RADAR_CFG" -p cli_port:="${cli[0]}" -p data_port:="${data[0]}" \
    -p clutter_removal:="$CLUTTER_REMOVAL" -r /radar/points:=/radar/live_points )
rc=$?
say "radar driver exited ($rc). Confirm onsite that the radar stopped."
exit $rc
