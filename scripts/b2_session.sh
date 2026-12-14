#!/bin/bash
# Real B2 field session on the operator VM: the engine behind scripts/b2 (the one-command launcher:
# pc4 radar, link, dashboard, health checks, supervisor). Run it directly for the parts below.
#   scripts/b2_session.sh start          link (run_remote_b2.sh) + dashboard (real_b2.launch.py)
#                                        + scene marker (tools/scene_mark.py); no pc4 radar, no
#                                        supervisor: use scripts/b2 up for the full session
#   scripts/b2_session.sh rec SCENE      record one scene into $BAG_DIR/<date>_<time>_SCENE
#                                        (closes the previous recording first)
#   scripts/b2_session.sh mark TEXT      scene mark: 0-9 = people in view, "s X Y" = floor mark,
#                                        other text = note (see tools/scene_mark.py)
#   scripts/b2_session.sh stop-rec       close the current recording
#   scripts/b2_session.sh restart-dash   restart only the dashboard (link and recording keep going)
#   scripts/b2_session.sh status
#   scripts/b2_session.sh stop           stop everything (recording first; also the supervisor and the
#                                        pc4 radar of scripts/b2 up), then check nothing is left
# Every part runs in its own process group, detached from the terminal (closing it stops nothing).
# Stopping sends SIGINT to the group (the recorder closes its bag cleanly), then TERM, then KILL.
# Recorded: radar, TF, alerts, scene marks, /b2/base_velocity and sampled /sportmodestate.
# replay_walk.py recomputes tracks; /tracks and /radar/foreground are left out on purpose.
#
# Settings (environment or <repo>/local.env; run_remote_b2.sh reads the same file):
#   POSE_OFFSET_S (-0.06)       pose_offset_s of the dashboard; CLUTTER_REMOVAL (false|auto) for the pc4 radar
#   BAG_DIR (~/rigsa_bags)      recordings; check_bag.py takes the newest folder here
#   RECORD_RAW_STATE=1          also record raw /sportmodestate (500 Hz, large) per scene into
#                               $BAG_DIR/raw/ (for ego-motion work); default off
#   DASH_ARGS                   extra real_b2.launch.py arguments, e.g. "static_doppler:=0.2"
#   LINK_WAIT_S (60)            seconds to wait for the first B2 pose
#   RIGSA_REMOTE_DIR, OPERATOR_DOMAIN, BRIDGE_DOMAIN, LOG_DIR  as in run_remote_b2.sh
# Needs a built workspace (colcon build --packages-select b2_radar rigsa_alpha). Never commands the
# robot: the link is run_remote_b2.sh's read-only route.
set -o pipefail

# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/b2_common.sh"
export BAG_DIR RECORD_RAW_STATE BRIDGE_DOMAIN
SESSION_SH=$(readlink -f -- "${BASH_SOURCE[0]}")
STATE=$LOG_DIR/session
FIFO=$STATE/marks.fifo
REC_CONFIG=$RIGSA_REPO/src/rigsa_alpha/rigsa_alpha/field_recording.py
PARTS=(rec raw marker dash link)                        # stop order
# Processes of a session, also when started by hand: start refuses to run next to them, stop
# reports any left over. OURS_PANELLESS is the same without a lone operator panel: `up --no-panel`
# (the panel's own Start button) runs next to the panel that hosts it.
OURS='run_remote_b2\.sh|b2_radar\.(b2_live_pose|cloud_relay)|zenoh-bridge-dds|real_b2\.launch\.py'
OURS+='|lib/rigsa_alpha/(detector|event_logger)|ros2 bag record|scene_mark\.py'
OURS+='|b2_session\.sh --b2 __(supervise|recover)'
OURS_PANELLESS=$OURS
OURS+='|lib/rigsa_alpha/operator_panel'

die() { echo "ERROR: $*" >&2; exit 1; }
say() { echo "[b2-session] $*"; }

# Job control: each background job gets its own process group (PGID = its PID), and SIGINT
# reaches it. Without it, bash starts background jobs with SIGINT ignored, so Ctrl+C/INT is lost.
set -m

pid_of() { b2_read_pid "$STATE/$1.pid" && echo "$PART_PID"; }
alive() { b2_pid_alive "$STATE/$1.pid"; }
# pgrep -f can match a zombie's comm even though its command line is empty.
pgrep_live() { pgrep -r R,S,D,T,t,I,W,K,P "$@"; }
group_empty() { ! pgrep_live -g "$1" >/dev/null; }

operator_env() { b2_ros_env "$OPERATOR_DOMAIN" '' workspace; }
recording_env() { b2_ros_env "$OPERATOR_DOMAIN" unitree workspace; }
bridge_env() { b2_ros_env "$BRIDGE_DOMAIN" unitree workspace; }
no_env() { :; }

launch() {       # launch PART ENV CMD...: own process group, no terminal, log/session_PART.log
    local part=$1 envf=$2 in=${LAUNCH_IN:-/dev/null}
    shift 2
    ( "$envf" || exit 1; exec nohup "$@" ) <> "$in" > "$LOG_DIR/session_$part.log" 2>&1 9>&- &
    local pid=$!
    b2_write_pid "$STATE/$part.pid" "$pid"
    rec_set "$part" running
}

stop_part() {    # stop_part PART SECONDS: INT to the group, then TERM, then KILL
    local part=$1 wait_s=$2 pid sig i
    [ ! -f "$STATE/part.$part" ] || rec_set "$part" stopped
    if ! b2_read_pid "$STATE/$part.pid" ||
        { b2_proc_stat "$PART_PID" && [ "$PROC_BIRTH" != "$PART_BIRTH" ]; }; then
        rm -f "$STATE/$part.pid"
        return 0
    fi
    pid=$PART_PID
    for sig in INT TERM KILL; do
        kill -s "$sig" -- "-$pid" 2>/dev/null
        for ((i = 0; i < wait_s * 4; i++)); do
            group_empty "$pid" && break 2
            sleep 0.25
        done
        [ "$sig" = KILL ] || say "$part: still running ${wait_s} s after SIG$sig"
        wait_s=5
    done
    group_empty "$pid" || say "WARNING: $part (process group $pid) did not stop"
    rm -f "$STATE/$part.pid"
}

wait_log() {     # wait_log PART REGEX SECONDS: 0 = line seen, 1 = part died, 2 = timed out
    local i
    for ((i = 0; i < $3 * 4; i++)); do
        grep -q -E "$2" "$LOG_DIR/session_$1.log" 2>/dev/null && return 0
        alive "$1" || return 1
        sleep 0.25
    done
    return 2
}
show_log() { echo "--- $LOG_DIR/session_$1.log (last lines)" >&2; tail -n "${2:-12}" "$LOG_DIR/session_$1.log" >&2; }

stop_rec() {
    local bag
    alive rec || alive raw || return 0
    bag=$(cat "$STATE/rec.bag" 2>/dev/null)
    stop_part rec 15
    stop_part raw 15
    say "recording closed: $bag ($(du -sh "$bag" 2>/dev/null | cut -f1))"
    printf '[b2-session] check it now: python3 src/rigsa_alpha/tools/check_bag.py %q\n' "$bag"
}

start_link() {   # --managed: the link records its tunnel and bridge here and stops itself on a stalled pose
    rm -f "$STATE/tunnel.pid" "$STATE/bridge.pid"
    launch link no_env bash "$RIGSA_REPO/scripts/run_remote_b2.sh" --managed "$STATE"
}
link_up() {      # start the link and wait for its first pose; 1 = failed and stopped (LINK_ERR)
    start_link
    case $(wait_log link '^\[remote-b2\] Running' "$LINK_WAIT_S"; echo $?) in
        0) return 0 ;;
        1) LINK_ERR="stopped during startup: $(log_error link)" ;;
        2) LINK_ERR="no B2 pose within $LINK_WAIT_S s"; stop_part link 20 ;;
    esac
    return 1
}
start_marker() {
    rm -f "$FIFO"
    mkfifo "$FIFO" || return 1
    # stdin read-write on the FIFO: the marker holds a writer itself, so it never sees EOF.
    LAUNCH_IN=$FIFO launch marker operator_env python3 -u "$RIGSA_REPO/src/rigsa_alpha/tools/scene_mark.py"
}
start_dash() {
    local -a args
    read -r -a args <<< "$DASH_ARGS"
    [[ -n "${DISPLAY:-}" || "${1:-}" = panel:=false ]] ||
        say "warning: DISPLAY is not set; the panel needs the operator desktop"
    launch dash recording_env ros2 launch rigsa_alpha real_b2.launch.py "${args[@]}" \
        "pose_offset_s:=$POSE_OFFSET_S" "$@"
}
wait_dash() {
    case $(wait_log dash 'Detector ready' 30; echo $?) in
        0) say "dashboard: $(grep -o -m1 'Detector parameters: .*' "$LOG_DIR/session_dash.log")" ;;
        1) show_log dash; say "the dashboard stopped during startup"; return 1 ;;
        2) show_log dash; say "warning: no 'Detector ready' within 30 s; see $LOG_DIR/session_dash.log" ;;
    esac
}

abort_start() {
    stop_part marker 5
    stop_dash
    stop_part link 20
    radar_stop || :
    rm -f "$FIFO" "$STATE/managed" "$STATE/stopping"
    die "$*"
}

require_idle() {   # [panel:=false]: the dashboard to start has no panel, so a hand-started panel may stay
    local p others pattern=$OURS
    [ "${1:-}" != panel:=false ] || pattern=$OURS_PANELLESS
    for p in supervisor "${PARTS[@]}"; do
        alive "$p" && die "a session is running ($p): use scripts/b2 status or scripts/b2 down"
    done
    others=$(pgrep_live -u "$(id -u)" -a -f "$pattern")
    [ -z "$others" ] || die "already running outside a session, stop these first:"$'\n'"$others"
    [ -f "$RIGSA_REPO/install/rigsa_alpha/share/rigsa_alpha/launch/real_b2.launch.py" ] ||
        die "workspace not built: colcon build --packages-select b2_radar rigsa_alpha"
    rm -f "$STATE"/*.pid "$STATE"/part.* "$STATE"/pc4.probe* "$STATE/unitree_env.result" \
        "$STATE/managed" "$STATE/stopping" "$FIFO" "$LOG_DIR"/session_*.log
}

cmd_start() {
    require_idle
    say "starting the link (scripts/run_remote_b2.sh) ..."
    if link_up; then
        grep -E '^\[remote-b2\] (pose|radar mount|tunnel)' "$LOG_DIR/session_link.log"
    else
        show_log link 20
        abort_start "the link failed: $LINK_ERR"
    fi

    start_dash
    wait_dash || abort_start "session not started"

    start_marker || abort_start "cannot start the scene marker"
    case $(wait_log marker '^Marking on' 15; echo $?) in
        0) ;;
        *) show_log marker; say "warning: the scene marker did not start; marks won't work" ;;
    esac
    say "session running (no pc4 radar, no supervisor). Open Recording in the operator panel, or use rec/mark as a CLI fallback."
}

cmd_rec() {
    local name=${1:-} plan bag raw_bag
    local -a config
    alive link || die "the link is not running: scripts/b2_session.sh start"
    plan=$(python3 "$REC_CONFIG" plan -- "$name") || die "could not plan a scene recording"
    stop_rec
    mapfile -t config <<< "$plan"
    bag=${config[0]}
    raw_bag=${config[1]}
    mkdir -p "$(dirname "$bag")"
    echo "$bag" > "$STATE/rec.bag"
    launch rec recording_env ros2 bag record -o "$bag" "${config[@]:3}"
    if [ "$RECORD_RAW_STATE" = 1 ]; then
        mkdir -p "$(dirname "$raw_bag")"
        launch raw bridge_env ros2 bag record -o "$raw_bag" "${config[2]}"
    fi
    case $(wait_log rec "Subscribed to topic '/radar/live_points'" 10; echo $?) in
        0) say "recording $bag" ;;
        1) show_log rec
           stop_part rec 15
           stop_part raw 15
           die "the recorder stopped" ;;
        2) say "recording $bag (no /radar/live_points yet: is the radar running on pc4?)" ;;
    esac
    if [ "$RECORD_RAW_STATE" = 1 ]; then
        if alive raw; then say "raw /sportmodestate -> $raw_bag"
        else show_log raw; say "warning: the raw /sportmodestate recorder stopped"; fi
    fi
    if alive marker; then send_mark "scene $name"; fi
}

send_mark() {
    local before
    alive marker || die "the scene marker is not running (scripts/b2_session.sh start)"
    before=$(wc -l < "$LOG_DIR/session_marker.log")
    printf '%s\n' "$*" 1<> "$FIFO"          # read-write open: never blocks
    sleep 0.3
    if [ "$(wc -l < "$LOG_DIR/session_marker.log")" -gt "$before" ]; then
        say "mark $(tail -n 1 "$LOG_DIR/session_marker.log")"
    else
        say "warning: the marker did not confirm '$*'; see $LOG_DIR/session_marker.log"
    fi
}

cmd_status() {
    local p bag
    for p in link dash marker rec raw; do
        if alive "$p"; then say "$(printf '%-7s' "$p") running (process group $(pid_of "$p"))"
        else say "$(printf '%-7s' "$p") stopped"; fi
    done
    if alive rec; then
        bag=$(cat "$STATE/rec.bag")
        say "recording $bag ($(du -sh "$bag" 2>/dev/null | cut -f1))"
    fi
    grep -E '^\[remote-b2\]' "$LOG_DIR/session_link.log" 2>/dev/null | tail -n 1 || :
}

panel_recorders() {
    local dash panel
    dash=$(pid_of dash) || return 1
    panel=$(pgrep_live -g "$dash" -f '/lib/rigsa_alpha/operator_panel' | head -n 1) || return 1
    [ -n "$panel" ] || return 1
    pgrep_live -P "$panel" -f 'ros2 bag record|rigsa_alpha[.]field_recording exec-recorder'
}

stop_dash() {
    local dash panel i
    if panel_recorders >/dev/null; then
        # The panel closes its bag before exit. Ask it first, before ros2 launch
        # signals and potentially escalates all its nodes at once.
        dash=$(pid_of dash)
        panel=$(pgrep_live -g "$dash" -f '/lib/rigsa_alpha/operator_panel' | head -n 1)
        if [ -n "$panel" ] && kill -INT "$panel" 2>/dev/null; then
            for ((i=0; i<88; i++)); do
                b2_proc_stat "$panel" && [[ "$PROC_STATE" != [ZXx] ]] || break
                sleep 0.25
            done
        fi
    fi
    stop_part dash 25
}

stop_local() {
    stop_rec
    stop_part marker 5
    stop_dash
    stop_part link 20
    rm -f "$FIFO" "$STATE/tunnel.pid" "$STATE/bridge.pid"
}

cmd_stop() {     # the supervisor first, so nothing is restarted; the recording next; the pc4 radar last
    local left rc=0
    request_stop
    stop_part supervisor 5
    stop_local
    radar_stop || rc=1
    rm -f "$STATE/managed" "$STATE/stopping" "$STATE"/part.* "$STATE"/pc4.probe* "$STATE/unitree_env.result"
    left=$(pgrep_live -u "$(id -u)" -a -f "$OURS")
    if [ -n "$left" ]; then
        say "still running (not stopped by this script):"
        echo "$left"
        return 1
    fi
    [ $rc = 0 ] || return 1
    say "stopped; nothing left running"
}

usage() { sed -n '2,/^set -o pipefail/p' "$SESSION_SH" | sed '$d'; }
b2_usage() {
    cat <<'EOF'
scripts/b2: real B2 session in one command (operator PC; the pc4 radar over ssh)
  up [--no-panel]        start the pc4 radar, link, dashboard (with the Unitree messages), scene
                         marker and supervisor, then print the health checklist; exit 1 if a required
                         check is red (the session keeps running so you can fix it)
  down                   stop everything: recording closed first, then the dashboard, the link and
                         the pc4 radar
  status [--json]        parts and checks; --json is the one object the dashboard reads
  check                  probe pc4 now and print the checklist (exit 1 if a required check is red)
  restart radar|link|dash|all
  logs radar|link|dash|marker|rec|supervisor
  set KEY VALUE ...      write CLUTTER_REMOVAL (false|auto) or POSE_OFFSET_S to local.env
  rec SCENE | mark TEXT | stop-rec   per-scene recording and scene marks (see b2_session.sh --help)
Settings are read from the environment or <repo>/local.env; see docs/real_b2.md.
EOF
}

# shellcheck source=/dev/null
source "$RIGSA_REPO/scripts/b2_control.sh"
B2_CLI=0
if [ "${1:-}" = --b2 ]; then B2_CLI=1; shift; fi
cmd=${1:-}
[ $# -eq 0 ] || shift
case "$cmd" in
    start|rec|stop-rec|restart-dash|up|restart) lock_session ;;
    stop|down) request_stop; lock_session 60 force ;;
esac
case "$cmd" in
    up) cmd_up "$@" ;;
    start) cmd_start ;;
    rec) cmd_rec "${1:-}" ;;
    mark) [ $# -gt 0 ] || die "mark needs text: 0-9, 's X Y' or a note"; send_mark "$*" ;;
    stop-rec) alive rec || alive raw || die "no recording running"; stop_rec ;;
    restart-dash) cmd_restart dash ;;
    restart) cmd_restart "$@" ;;
    stop|down) cmd_stop ;;
    status)
        if [ "$B2_CLI" = 1 ]; then
            case "${1:-}" in
                '') render status ;;
                --json) render json ;;
                *) die "status [--json]" ;;
            esac
        else
            cmd_status
        fi ;;
    check) cmd_check ;;
    logs) cmd_logs "$@" ;;
    set) cmd_set "$@" ;;
    __supervise) supervise ;;
    __recover) cmd_recover "$@" ;;
    -h|--help|help|'') if [ "$B2_CLI" = 1 ]; then b2_usage; else usage; fi ;;
    *) die "unknown command '$cmd' (see --help)" ;;
esac
