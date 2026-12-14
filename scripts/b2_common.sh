# Read only the real-B2 settings; the room and simulation use rigsa_common.sh.
RIGSA_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=/dev/null
[ ! -f "$RIGSA_REPO/local.env" ] || source "$RIGSA_REPO/local.env"
: "${RIGSA_REMOTE_DIR:=$HOME/.local/share/rigsa-remote-b2}"
: "${B2_SSH:=success26-equipo1@100.106.72.10}"
: "${B2_LOCAL_PORT:=30447}"
: "${OPERATOR_DOMAIN:=7}"
: "${BRIDGE_DOMAIN:=42}"
: "${WINDOW_CHECK_S:=60}"
: "${LOG_DIR:=$RIGSA_REPO/log}"
: "${RADAR_MOUNT=0.34 0 0.30 0 0 3.14159}"
: "${RADAR_KEEP_STAMP:=0}"
: "${POSE_RATE_HZ:=20}"
: "${POSE_OFFSET_S:=-0.06}"
: "${CLUTTER_REMOVAL:=false}"
: "${RADAR_ALLOW_IN_TEST:=0}"
: "${RADAR_MOTION_TOPIC:=/sportmodestate}"
: "${BAG_DIR:=$HOME/rigsa_bags}"
: "${RECORD_RAW_STATE:=0}"
: "${DASH_ARGS:=}"
: "${LINK_WAIT_S:=60}"
LO_XML=$RIGSA_REMOTE_DIR/cyclonedds-lo.xml
UNITREE_SETUP=$RIGSA_REMOTE_DIR/unitree_ws/install/setup.bash
SSH_OPTS=(-o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=3)

b2_loopback_config() {
    local tmp
    mkdir -p "$RIGSA_REMOTE_DIR" || return 1
    tmp=$(mktemp "$LO_XML.XXXXXX") || return 1
    cat > "$tmp" <<'EOF'
<?xml version="1.0" encoding="UTF-8" ?>
<CycloneDDS>
  <Domain id="any">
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
    mv -f -- "$tmp" "$LO_XML"
}

b2_ros_env() {  # DOMAIN [unitree] [workspace]; only call from a subshell
    unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE ROS_DISCOVERY_SERVER
    # shellcheck source=/dev/null
    source /opt/ros/humble/setup.bash || return 1
    # shellcheck source=/dev/null
    if [ "${3:-}" = workspace ]; then source "$RIGSA_REPO/install/setup.bash" || return 1; fi
    # shellcheck source=/dev/null
    if [ "${2:-}" = unitree ]; then source "$UNITREE_SETUP" || return 1; fi
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI="file://$LO_XML"
    export ROS_LOCALHOST_ONLY=0 ROS_DOMAIN_ID=$1
}

b2_proc_stat() {  # PID: set PROC_BIRTH and PROC_STATE from the same kernel snapshot
    local stat
    local -a fields
    read -r stat 2>/dev/null < "/proc/$1/stat" || return 1
    read -r -a fields <<< "${stat##*) }"
    PROC_STATE=${fields[0]} PROC_BIRTH=${fields[19]}
}

b2_write_pid() {  # FILE PID; PID birth check prevents signalling an unrelated recycled PID
    local tmp=$1.$BASHPID
    b2_proc_stat "$2" || return 1
    printf '%s %s %s\n' "$2" "$PROC_BIRTH" "$(date +%s)" > "$tmp" && mv -f -- "$tmp" "$1"
}

b2_read_pid() {  # FILE: set PART_PID, PART_BIRTH and PART_SINCE (or empty on missing file)
    PART_PID= PART_BIRTH= PART_SINCE=
    read -r PART_PID PART_BIRTH PART_SINCE 2>/dev/null < "$1"
}

b2_pid_alive() {
    b2_read_pid "$1" && b2_proc_stat "$PART_PID" &&
        [ "$PROC_BIRTH" = "$PART_BIRTH" ] && [[ "$PROC_STATE" != [ZXx] ]]
}
