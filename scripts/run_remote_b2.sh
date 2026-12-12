#!/bin/bash
# REMOTE READ of the real B2 through RIGSA's official route ("lectura remota"), Humble operator side.
#   scripts/run_remote_b2.sh               run until Ctrl+C; start the operator panel in another terminal
#   scripts/run_remote_b2.sh --check [S]   start, verify map -> base_link for S seconds (default 10), stop
# One-time setup first: scripts/setup_remote_b2.sh
#
# Data path (one way, read-only):
#   pc4: RIGSA zenoh-bridge-dds on 127.0.0.1:30447 (mirror domain 42, allow-listed topics only)
#     == ssh -L ==> local zenoh-bridge-dds (client) -> DDS domain BRIDGE_DOMAIN, loopback only
#     -> pose:  b2_live_pose tap (/sportmodestate) | relay -> /tf map -> base_link
#     -> radar: b2_radar.cloud_relay -> /radar/live_points (radar_link)
#     both on OPERATOR_DOMAIN, CycloneDDS on loopback only.
# Both ends refuse data from the operator side: RIGSA's bridge accepts only subscriptions, and the local
# bridge only sends subscriptions (zenoh access control), so nothing here can reach the robot.
# Radar clouds arrive only once RIGSA allows rt/radar/live_points and pc4 runs scripts/run_pc4_radar.sh;
# until then the panel shows the pose and "radar 0 Hz".
#
# Optional settings (environment or <repo>/local.env):
#   RADAR_MOUNT="x y z yaw pitch roll"   publish the static base_link -> radar_link (metres, radians)
#   RADAR_KEEP_STAMP=1                   keep pc4's cloud stamps (only with synchronised clocks);
#                                        default restamps on receive, like the pose
#   POSE_RATE_HZ (20)                    rate of map -> base_link
#   B2_SSH, B2_LOCAL_PORT, OPERATOR_DOMAIN, BRIDGE_DOMAIN, RIGSA_REMOTE_DIR, WINDOW_CHECK_S, LOG_DIR
# Works only during a RIGSA access window: checked over SSH before the tunnel opens and every
# WINDOW_CHECK_S seconds; when it closes, everything stops. Never point this at the robot network.
set -o pipefail

RIGSA_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$RIGSA_REPO/local.env" ] && source "$RIGSA_REPO/local.env"
: "${B2_SSH:=success26-equipo1@100.106.72.10}"          # team account on pc4 (Tailscale)
: "${B2_LOCAL_PORT:=30447}"                             # local end of the tunnel
: "${RIGSA_REMOTE_DIR:=$HOME/.local/share/rigsa-remote-b2}"
: "${OPERATOR_DOMAIN:=7}"                               # domain of /tf and the radar for the operator panel
: "${BRIDGE_DOMAIN:=42}"                                # local loopback domain written by the bridge
: "${WINDOW_CHECK_S:=60}"
: "${LOG_DIR:=$RIGSA_REPO/log}"
: "${RADAR_MOUNT:=}"
: "${RADAR_KEEP_STAMP:=0}"
: "${POSE_RATE_HZ:=20}"     # tap rate; the panel needs ~10 Hz and falls behind on /tf at 50 Hz with radar
REMOTE_PORT=30447                                       # fixed by RIGSA (corte.nft, b2.json5)
TOPICS='^rt/(sportmodestate|radar/live_points)$'       # requested from RIGSA's bridge

die() { echo "ERROR: $*" >&2; exit 1; }
say() { echo "[remote-b2] $*"; }

CHECK_S=
case "${1:-}" in
    '') ;;
    --check) CHECK_S=${2:-10}; [[ "$CHECK_S" =~ ^[0-9]+$ ]] && [ "$CHECK_S" -ge 3 ] || die "--check needs seconds >= 3" ;;
    -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    *) die "unknown option '$1' (see --help)" ;;
esac

# ---- pre-checks (nothing started yet)
for v in OPERATOR_DOMAIN BRIDGE_DOMAIN; do
    [[ "${!v}" =~ ^[0-9]+$ ]] && [ "${!v}" -le 101 ] || die "$v must be an integer 0-101"
done
[[ "$POSE_RATE_HZ" =~ ^[0-9]+$ ]] && [ "$POSE_RATE_HZ" -ge 5 ] || die "POSE_RATE_HZ must be an integer >= 5"
[ "$OPERATOR_DOMAIN" != "$BRIDGE_DOMAIN" ] || die "OPERATOR_DOMAIN and BRIDGE_DOMAIN must differ"
[ "$OPERATOR_DOMAIN" != 0 ] || say "warning: OPERATOR_DOMAIN=0 is the ROS default; another domain is safer"
MOUNT=()
if [ -n "$RADAR_MOUNT" ]; then
    read -r -a MOUNT <<<"$RADAR_MOUNT"
    num='^[-+]?([0-9]+\.?[0-9]*|\.[0-9]+)$'
    [ "${#MOUNT[@]}" -eq 6 ] || die "RADAR_MOUNT needs 6 numbers: x y z yaw pitch roll"
    for n in "${MOUNT[@]}"; do [[ "$n" =~ $num ]] || die "RADAR_MOUNT: '$n' is not a number"; done
fi
BRIDGE=$RIGSA_REMOTE_DIR/zenoh/run-bridge.sh
UNITREE_SETUP=$RIGSA_REMOTE_DIR/unitree_ws/install/setup.bash
[ -x "$BRIDGE" ] && [ -f "$UNITREE_SETUP" ] || die "not set up: run scripts/setup_remote_b2.sh"
[ -f /opt/ros/humble/setup.bash ] || die "ROS 2 Humble not found"
[ -f /opt/ros/humble/lib/librmw_cyclonedds_cpp.so ] || die "install ros-humble-rmw-cyclonedds-cpp"
for c in ssh ss mkfifo; do command -v "$c" >/dev/null || die "'$c' is required"; done
if ss -Hltn "sport = :$B2_LOCAL_PORT" | grep -q .; then
    die "local port $B2_LOCAL_PORT is in use (another run_remote_b2.sh or tunnel?); set B2_LOCAL_PORT"
fi
pgrep -u "$(id -u)" -f 'b2_radar.(b2_live_pose (tap|relay)|cloud_relay)' >/dev/null &&
    die "a b2_live_pose or cloud_relay process is already running: stop it first"

SSH_OPTS=(-o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=15)
# 0 = window open, 1 = window closed, 2 = SSH failed (message in $WINDOW_MSG)
window_check() {
    WINDOW_MSG=$(ssh "${SSH_OPTS[@]}" "$B2_SSH" true 2>&1) && return 0
    grep -q -i -E 'ventana de acceso|access window' <<<"$WINDOW_MSG" && return 1
    return 2
}
window_check
case $? in
    1) die "no B2 access window is open right now (pc4: \"${WINDOW_MSG##*$'\n'}\")" ;;
    2) die "SSH to $B2_SSH failed: $WINDOW_MSG" ;;
esac
say "access window open on $B2_SSH"

# ---- configuration files
mkdir -p "$LOG_DIR" "$RIGSA_REMOTE_DIR"
# CycloneDDS on lo only, unicast discovery: shared by the bridge, the relays and the operator panel.
LO_XML=$RIGSA_REMOTE_DIR/cyclonedds-lo.xml
cat > "$LO_XML" <<'EOF'
<?xml version="1.0" encoding="UTF-8" ?>
<!-- Written by scripts/run_remote_b2.sh: loopback-only DDS for the remote read and the operator panel. -->
<CycloneDDS>
  <Domain Id="any">
    <General>
      <Interfaces><NetworkInterface name="lo"/></Interfaces>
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
RT=$(mktemp -d "${XDG_RUNTIME_DIR:-/tmp}/rigsa-remote-b2.XXXXXX") || die "cannot create a runtime directory"
mkfifo "$RT/pose.fifo"
# Local client bridge, receive only: it may declare subscriptions and accept data, never send data,
# queries or replies (mirror image of RIGSA's b2.json5).
cat > "$RT/bridge.json5" <<EOF
{
  "mode": "client",
  "connect": { "endpoints": ["tcp/127.0.0.1:$B2_LOCAL_PORT"] },
  "scouting": { "multicast": { "enabled": false }, "gossip": { "enabled": false } },
  "plugins": { "dds": { "domain": $BRIDGE_DOMAIN, "allow": ["$TOPICS"] } },
  "access_control": {
    "enabled": true,
    "default_permission": "deny",
    "rules": [
      { "id": "in-data", "messages": ["put", "delete"], "flows": ["ingress"],
        "permission": "allow", "key_exprs": ["**"] },
      { "id": "out-subscribe", "messages": ["declare_subscriber"], "flows": ["egress"],
        "permission": "allow", "key_exprs": ["**"] }
    ],
    "subjects": [{ "id": "all" }],
    "policies": [{ "rules": ["in-data", "out-subscribe"], "subjects": ["all"] }]
  }
}
EOF

# Every ROS process here: CycloneDDS on lo. Bridge side also gets the unitree_go messages.
ros_env() {   # ros_env DOMAIN
    unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE ROS_DISCOVERY_SERVER
    source /opt/ros/humble/setup.bash || return 1
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI="file://$LO_XML" ROS_LOCALHOST_ONLY=0
    export ROS_DOMAIN_ID=$1 PYTHONPATH="$RIGSA_REPO/src/b2_radar${PYTHONPATH:+:$PYTHONPATH}"
}
bridge_env() { ros_env "$BRIDGE_DOMAIN" && source "$UNITREE_SETUP"; }
operator_env() { ros_env "$OPERATOR_DOMAIN"; }

PIDS=()        # "NAME:PID", stopped in this order
stop_pid() {   # stop_pid PID: TERM, wait up to 3 s, then KILL
    [ -n "$1" ] && kill -0 "$1" 2>/dev/null || return 0
    kill -TERM "$1" 2>/dev/null
    for _ in 1 2 3 4 5 6; do kill -0 "$1" 2>/dev/null || return 0; sleep 0.5; done
    kill -KILL "$1" 2>/dev/null
}
cleanup() {
    trap - EXIT INT TERM
    local p
    for p in "${PIDS[@]}"; do stop_pid "${p#*:}"; done
    wait 2>/dev/null
    rm -rf "$RT"
    say "stopped (logs in $LOG_DIR/remote_b2_*.log)"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
started() { PIDS+=("$1:$2"); }
show_logs() {
    local f
    for f in tunnel bridge tap relay radar mount; do
        [ -f "$LOG_DIR/remote_b2_$f.log" ] || continue
        echo "--- $LOG_DIR/remote_b2_$f.log (last lines)" >&2
        sed 's/\x1b\[[0-9;]*m//g' "$LOG_DIR/remote_b2_$f.log" | grep -v -E 'Zenoh Config\(|^\s*$' | tail -n 5 >&2
    done
}
all_alive() {  # dies naming the first stopped process
    local p
    for p in "${PIDS[@]}"; do
        kill -0 "${p#*:}" 2>/dev/null || { show_logs; die "${p%%:*} stopped${1:+ $1}"; }
    done
}

# ---- start: tunnel -> bridge -> tap | relay, radar relay, optional mount
rm -f "$LOG_DIR"/remote_b2_*.log
ssh "${SSH_OPTS[@]}" -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
    -L "127.0.0.1:$B2_LOCAL_PORT:127.0.0.1:$REMOTE_PORT" "$B2_SSH" > "$LOG_DIR/remote_b2_tunnel.log" 2>&1 &
started tunnel $!
for _ in $(seq 40); do
    ss -Hltn "sport = :$B2_LOCAL_PORT" | grep -q . && break
    all_alive "while opening"
    sleep 0.25
done
ss -Hltn "sport = :$B2_LOCAL_PORT" | grep -q . || die "SSH tunnel did not open local port $B2_LOCAL_PORT"
say "tunnel 127.0.0.1:$B2_LOCAL_PORT -> pc4 127.0.0.1:$REMOTE_PORT"

CYCLONEDDS_URI="file://$LO_XML" "$BRIDGE" -c "$RT/bridge.json5" > "$LOG_DIR/remote_b2_bridge.log" 2>&1 &
started bridge $!
( bridge_env && exec python3 -m b2_radar.b2_live_pose tap --ros-args -p max_rate_hz:="$POSE_RATE_HZ.0" ) > "$RT/pose.fifo" 2> "$LOG_DIR/remote_b2_tap.log" &
started tap $!
( operator_env && exec python3 -m b2_radar.b2_live_pose relay --ros-args -p zero_z:=true ) < "$RT/pose.fifo" > "$LOG_DIR/remote_b2_relay.log" 2>&1 &
started relay $!
stamp_opt=(); [ "$RADAR_KEEP_STAMP" = 1 ] && stamp_opt=(--keep-stamp)
( operator_env && exec python3 -m b2_radar.cloud_relay --from-domain "$BRIDGE_DOMAIN" \
    --to-domain "$OPERATOR_DOMAIN" "${stamp_opt[@]}" ) > "$LOG_DIR/remote_b2_radar.log" 2>&1 &
started radar $!
if [ ${#MOUNT[@]} -eq 6 ]; then
    # The binary itself, not `ros2 run` (which would leave it running when stopped).
    ( operator_env && exec /opt/ros/humble/lib/tf2_ros/static_transform_publisher --x "${MOUNT[0]}" --y "${MOUNT[1]}" \
        --z "${MOUNT[2]}" --yaw "${MOUNT[3]}" --pitch "${MOUNT[4]}" --roll "${MOUNT[5]}" \
        --frame-id base_link --child-frame-id radar_link ) > "$LOG_DIR/remote_b2_mount.log" 2>&1 &
    started mount $!
fi

for _ in $(seq 100); do     # up to 25 s for the first relayed pose
    grep -q 'Relaying map -> base_link' "$LOG_DIR/remote_b2_relay.log" 2>/dev/null && break
    all_alive "during startup"
    sleep 0.25
done
grep -q 'Relaying map -> base_link' "$LOG_DIR/remote_b2_relay.log" ||
    { show_logs; die "no B2 pose arrived within 25 s (is the mirror running? see logs above)"; }
say "pose: map -> base_link on ROS_DOMAIN_ID=$OPERATOR_DOMAIN"
if [ ${#MOUNT[@]} -eq 6 ]; then
    say "radar mount: base_link -> radar_link = ${MOUNT[*]}"
else
    say "radar mount: not published (set RADAR_MOUNT to place radar points on the map)"
fi

radar_rate() {   # radar_rate SECONDS: prints the average rate or nothing
    ( operator_env && timeout "$1s" ros2 topic hz /radar/live_points 2>/dev/null ) | grep 'average rate' | tail -n 1
}

# ---- check mode: verify fresh TF (required) and radar (reported), then stop
if [ -n "$CHECK_S" ]; then
    out=$( operator_env && timeout "${CHECK_S}s" stdbuf -oL ros2 run tf2_ros tf2_echo map base_link 2>&1 )
    n=$(grep -c '^At time' <<<"$out")
    grep -E '^At time|Translation|Quaternion' <<<"$out" | tail -n 3
    [ "$n" -ge 2 ] || die "tf2_echo got $n transforms in ${CHECK_S}s"
    say "PASS pose: $n map -> base_link transforms in ${CHECK_S}s"
    rate=$(radar_rate 6)
    if [ -n "$rate" ]; then
        say "radar: /radar/live_points ${rate#*: } Hz"
    else
        say "radar: no /radar/live_points (needs RIGSA's allow list and the radar running on pc4)"
    fi
    exit 0
fi

cat <<EOF
[remote-b2] Running. Operator panel, in another terminal from $RIGSA_REPO:
    source /opt/ros/humble/setup.bash && source install/setup.bash
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file://$LO_XML
    export ROS_DOMAIN_ID=$OPERATOR_DOMAIN ROS_LOCALHOST_ONLY=0
    ros2 run rigsa_alpha operator_panel --ros-args -p real_b2:=true
[remote-b2] Ctrl+C here stops the tunnel, bridge and relays.
EOF

# ---- supervise: any process down or window closed -> stop everything
last_check=$SECONDS
radar_seen=0
while true; do
    all_alive "unexpectedly"
    if [ $radar_seen = 0 ] && grep -q 'Relaying radar clouds' "$LOG_DIR/remote_b2_radar.log" 2>/dev/null; then
        radar_seen=1
        say "radar: clouds arriving on /radar/live_points"
    fi
    if (( SECONDS - last_check >= WINDOW_CHECK_S )); then
        last_check=$SECONDS
        window_check
        case $? in
            1) say "the B2 access window closed; stopping"; exit 0 ;;
            2) say "warning: window check over SSH failed: $WINDOW_MSG" ;;
        esac
    fi
    sleep 2
done
