# Managed real-B2 session (scripts/b2): pc4 radar over ssh, health checks, supervisor, status JSON.
# Sourced by b2_session.sh after its part helpers (launch, stop_part, start_link, ...); not run.
#
# State lives in $STATE (= $LOG_DIR/session):
#   <part>.pid        process of a local part (see b2_common.sh); the pc4 radar has none
#   part.<name>       record of one part: state, since, restarts, fails, next retry, last error
#   pc4.probe         last ssh probe of pc4 (taken by up, check and the supervisor)
#   managed           the session was started by `up` (the supervisor watches it)
#   stopping          `down` is running: nothing may be restarted any more
#   radar.wanted      a radar may be running on pc4 and `down` must stop it
#   lock              one mutating command at a time (flock, fd 9)
US=$'\x1f'
PC4_SCRIPT=$RIGSA_REPO/scripts/run_pc4_radar.sh
: "${B2_TICK_S:=2}"                  # supervisor period
: "${PC4_PROBE_S:=10}"               # pc4 probe period
: "${B2_STABLE_S:=60}"               # a part running this long has earned its backoff back
: "${B2_BACKOFF_S:=1 2 5 10 30}"     # restart delays, the last one repeats
: "${PC4_SSH_TIMEOUT_S:=30}"
REQUIRED_CHECKS=(ssh_pc4 pc4_guard radar_process tunnel bridge unitree_env)
NUM_RE='^[-+]?([0-9]+\.?[0-9]*|\.[0-9]+)$'

now() { printf '%(%s)T' -1; }
shq() { printf "'%s'" "${1//\'/\'\\\'\'}"; }
clean_line() {   # one printable line, at most 200 characters
    local s
    s=$(sed -e 's/\x1b\[[0-9;]*m//g' <<< "$1" | tr -d '\000-\010\013-\037' | tr '\t' ' ')
    s=${s#ERROR: }
    printf '%.200s' "$s"
}
last_error() {   # TEXT: its last ERROR line, else its last non-empty line
    local line
    line=$(grep -a '^ERROR:' <<< "$1" | tail -n 1)
    [ -n "$line" ] || line=$(grep -a -v '^[[:space:]]*$' <<< "$1" | tail -n 1)
    clean_line "$line"
}
log_error() { [ ! -f "$LOG_DIR/session_$1.log" ] || last_error "$(tail -n 40 "$LOG_DIR/session_$1.log")"; }
radar_error() {  # OUTPUT of a failed pc4 start: the failed checks, else the last error line
    local fails
    fails=$(grep -a ' FAIL ' <<< "$1" | sed -e 's/.* FAIL //' | paste -s -d ';' - | sed 's/;/; /g')
    if [ -n "$fails" ]; then clean_line "$fails"; else last_error "$1"; fi
}
managed_session() { [ -e "$STATE/managed" ]; }
lock_busy() { [ -e "$STATE/lock" ] && ! flock -n "$STATE/lock" true 2>/dev/null; }

lock_session() {   # [WAIT_S [force]]: one mutating command at a time; fd 9 is closed for every part
    mkdir -p "$STATE" || die "cannot create $STATE"
    exec 9> "$STATE/lock" || die "cannot open the session lock"
    flock -w "${1:-120}" 9 && return 0
    [ "${2:-}" = force ] || die "another scripts/b2 command holds the session lock"
    say "warning: another scripts/b2 command still holds the session lock; stopping anyway"
}
request_stop() { [ ! -d "$STATE" ] || touch "$STATE/stopping"; }

# ---- part records
rec_read() {   # NAME: R_STATE R_SINCE R_RESTARTS R_FAILS R_NEXT R_ERR
    R_STATE='' R_SINCE=0 R_RESTARTS=0 R_FAILS=0 R_NEXT=0 R_ERR=''
    IFS=$US read -r R_STATE R_SINCE R_RESTARTS R_FAILS R_NEXT R_ERR 2>/dev/null < "$STATE/part.$1" || :
}
rec_write() {  # NAME STATE SINCE RESTARTS FAILS NEXT ERR
    local tmp=$STATE/part.$1.$BASHPID
    printf '%s\x1f%s\x1f%s\x1f%s\x1f%s\x1f%s\n' "$2" "$3" "$4" "$5" "$6" "$(clean_line "$7")" > "$tmp" &&
        mv -f -- "$tmp" "$STATE/part.$1"
}
rec_set() {    # NAME STATE [ERROR]: change the state, keep the counters
    rec_read "$1"
    [ "$R_STATE" = "$2" ] || R_SINCE=$(now)
    rec_write "$1" "$2" "$R_SINCE" "$R_RESTARTS" "$R_FAILS" "$R_NEXT" "${3-$R_ERR}"
}
rec_reset() {  # NAME: an operator action starts the backoff over
    rec_read "$1"
    rec_write "$1" "$R_STATE" "$R_SINCE" "$R_RESTARTS" 0 0 "$R_ERR"
}

# ---- pc4 over ssh: run_pc4_radar.sh is piped to `bash -s`, so pc4 needs no copy of this script
pc4_env() {
    local v out=
    for v in CLUTTER_REMOVAL RADAR_ALLOW_IN_TEST RADAR_MOTION_TOPIC PC4_REPO RADAR_CFG; do
        [ -z "${!v:-}" ] || out+=" $v=$(shq "${!v}")"
    done
    [ -z "${PC4_UNITREE_SETUP:-}" ] || out+=" UNITREE_SETUP=$(shq "$PC4_UNITREE_SETUP")"
    printf '%s' "$out"
}
pc4_ssh() {    # ACTION: run_pc4_radar.sh ACTION on pc4 with the configured settings
    timeout --foreground "${PC4_SSH_TIMEOUT_S}s" ssh "${SSH_OPTS[@]}" "$B2_SSH" \
        "env$(pc4_env) bash -s -- $1" < "$PC4_SCRIPT" 9>&-
}
probe_pc4() {  # one ssh round trip: pc4 clock, RIGSA guard and radar state, cached in pc4.probe
    local t0 t1 out rc tmp=$STATE/pc4.probe.$BASHPID
    t0=$(now)
    out=$(pc4_ssh --managed-status 2>&1)
    rc=$?
    t1=$(now)
    { printf '%s %s %s\n' "$t0" "$t1" "$rc"; printf '%s\n' "$out"; } > "$tmp" &&
        mv -f -- "$tmp" "$STATE/pc4.probe"
}
read_probe() { # PROBE_*: the cached probe; returns 1 when there is none
    PROBE_T0='' PROBE_T1='' PROBE_RC='' PROBE_CLOCK='' PROBE_OFFSET='' PROBE_GUARD='' PROBE_GUARD_MSG=''
    PROBE_RADAR='' PROBE_RADAR_INFO='' PROBE_NOISE=''
    local tag key val
    [ -f "$STATE/pc4.probe" ] || return 1
    {
        read -r PROBE_T0 PROBE_T1 PROBE_RC
        while IFS=$'\t' read -r tag key val || [ -n "$tag" ]; do
            if [ "$tag" != B2_PC4 ]; then
                [ -z "$tag" ] || PROBE_NOISE=$(clean_line "$tag${key:+ $key}${val:+ $val}")
                continue
            fi
            case $key in
                clock) PROBE_CLOCK=$val ;;
                guard-ok) PROBE_GUARD=ok PROBE_GUARD_MSG=$val ;;
                guard-fail) PROBE_GUARD=fail PROBE_GUARD_MSG=$val ;;
                radar-running) PROBE_RADAR=running PROBE_RADAR_INFO=$val ;;
                radar-stopped) PROBE_RADAR=stopped PROBE_RADAR_INFO=$val ;;
            esac
        done
    } < "$STATE/pc4.probe"
    [[ "$PROBE_T0" =~ ^[0-9]+$ && "$PROBE_T1" =~ ^[0-9]+$ ]] || return 1
    if [ "$PROBE_RC" = 0 ] && [[ "$PROBE_CLOCK" =~ ^[0-9]+$ ]]; then
        PROBE_OFFSET=$((PROBE_CLOCK - (PROBE_T0 + PROBE_T1) / 2))
    else
        PROBE_CLOCK=
    fi
}
probe_fresh() {  # 0 when the cached probe is recent enough to be believed
    [ -n "$PROBE_T1" ] && (( $(now) - PROBE_T1 <= PC4_PROBE_S * 3 + PC4_SSH_TIMEOUT_S ))
}
probe_reached() { probe_fresh && [ -n "$PROBE_CLOCK" ]; }
ssh_hint() {     # one line telling what to do about the last failed probe
    case $PROBE_NOISE in
        *[Vv]entana*|*[Aa]ccess\ window*) echo "no RIGSA access window is open: ask RIGSA to open one, then run scripts/b2 up" ;;
        *[Hh]ost\ key*) echo "pc4 host key not accepted yet: run 'ssh $B2_SSH' once by hand (RIGSA access window open), check the fingerprint with RIGSA, answer yes, then exit" ;;
        *Permission\ denied*) echo "ssh key refused by pc4: check B2_SSH ($B2_SSH) and your key" ;;
        *) echo "pc4 unreachable: check Tailscale/VPN and B2_SSH ($B2_SSH)" ;;
    esac
}

# ---- radar on pc4
radar_start() {  # restart the managed radar with the configured settings; 0 ok, 1 failed (RADAR_ERR)
    local out
    RADAR_ERR=
    touch "$STATE/radar.wanted"
    out=$(pc4_ssh --managed-stop 2>&1) || { RADAR_ERR=$(radar_error "$out"); return 1; }
    out=$(pc4_ssh --managed-start 2>&1) || { RADAR_ERR=$(radar_error "$out"); return 1; }
    return 0
}
radar_bring_up() {   # radar_start plus its record and a fresh probe; 0 started
    local rc=0
    radar_start || rc=1
    probe_pc4
    read_probe
    if [ "$PROBE_GUARD" = fail ]; then
        rec_set radar failed "$PROBE_GUARD_MSG"
        RADAR_ERR=$PROBE_GUARD_MSG
        rc=1
    elif [ $rc = 0 ]; then
        rec_set radar running
    else
        rec_set radar reconnecting "$RADAR_ERR"
    fi
    return $rc
}
radar_stop() {   # stop the managed radar on pc4 when one may be running; 0 ok
    local out
    [ -e "$STATE/radar.wanted" ] || return 0
    if out=$(pc4_ssh --managed-stop 2>&1); then
        rm -f "$STATE/radar.wanted"
        rec_set radar stopped
        return 0
    fi
    say "WARNING: could not stop the radar on pc4: $(last_error "$out")"
    say "stop it there: ssh $B2_SSH, then scripts/run_pc4_radar.sh --managed-stop (or scripts/b2 down once the window is open)"
    return 1
}

# ---- part status
part_alive() {   # PART: 0 running (PART_SINCE), 1 not running, 2 unknown (pc4 not probed)
    PART_SINCE=
    case $1 in
        radar)
            read_probe && probe_reached || return 2
            [ "$PROBE_RADAR" = running ] || return 1
            [[ "$PROBE_RADAR_INFO" =~ ^[0-9]+$ ]] && PART_SINCE=$((PROBE_RADAR_INFO - PROBE_OFFSET)) ;;
        rec) alive rec || alive raw || panel_recorders > /dev/null ;;
        *) alive "$1" ;;
    esac
}
part_status() {  # PART: P_STATE P_SINCE P_RESTARTS P_ERR
    local p=$1 st=0 sup=0 supervised=0 intent
    rec_read "$p"
    P_RESTARTS=$R_RESTARTS P_ERR=$R_ERR P_SINCE=
    [ "$R_SINCE" = 0 ] || P_SINCE=$R_SINCE
    part_alive "$p" || st=$?
    if [ $st = 0 ]; then P_STATE=running P_SINCE=$PART_SINCE; return; fi
    alive supervisor && sup=1
    case $p in link|radar) supervised=1 ;; esac
    intent=$R_STATE
    case $intent in
        starting|reconnecting)
            if [ $sup = 1 ] || lock_busy; then P_STATE=$intent
            else P_STATE=failed; P_ERR=${P_ERR:-supervisor not running}; fi ;;
        failed) P_STATE=failed ;;
        running)
            if [ $st = 2 ] && [ $sup = 1 ]; then
                P_STATE=running
            elif [ $st = 1 ] && [ $supervised = 1 ] && [ $sup = 1 ]; then
                P_STATE=reconnecting
            else
                P_STATE=failed
                [ $st != 2 ] || P_ERR=${P_ERR:-status unknown: supervisor not running}
            fi
            if [ -z "$P_ERR" ] && [ "$p" != radar ]; then P_ERR=$(log_error "$p"); fi
            [ "$P_STATE" != failed ] || [ -n "$P_ERR" ] || P_ERR="exited unexpectedly" ;;
        *) P_STATE=stopped ;;
    esac
}

# ---- checks and the report; b2_report.py renders the NUL-separated stream
chk() { printf 'check\0%s\0%s\0%s\0%s\0%s\0' "$@"; }   # ID LABEL OK VALUE HINT
unitree_import_test() {   # does the operator environment import the Unitree messages?
    local out
    if out=$( (b2_ros_env "$OPERATOR_DOMAIN" unitree workspace &&
        python3 -c 'from unitree_go.msg import SportModeState' ) 2>&1); then
        printf 'ok\n' > "$STATE/unitree_env.result"
    else
        printf 'fail\x1f%s\n' "$(last_error "$out")" > "$STATE/unitree_env.result"
    fi
}
emit_unitree_check() {
    local label="Unitree messages for the dashboard and recorder"
    local hint="scripts/setup_remote_b2.sh builds unitree_go; then scripts/b2 restart dash" prefix result msg pid
    local env_file
    prefix=${UNITREE_SETUP%/setup.bash}
    if [ ! -f "$UNITREE_SETUP" ]; then
        chk unitree_env "$label" false "missing $UNITREE_SETUP" "$hint"
        return
    fi
    if [ -f "$STATE/unitree_env.result" ] && [ "$STATE/unitree_env.result" -nt "$UNITREE_SETUP" ]; then
        IFS=$US read -r result msg < "$STATE/unitree_env.result"
        if [ "$result" = fail ]; then
            chk unitree_env "$label" false "import failed: $msg" "$hint"
            return
        fi
    fi
    if alive dash; then
        pid=$PART_PID
        env_file=/proc/$pid/environ
        if [ -r "$env_file" ] && ! tr '\0' '\n' < "$env_file" | grep -a '^AMENT_PREFIX_PATH=' | grep -a -q -F -- "$prefix"; then
            chk unitree_env "$label" false "dashboard (pid $pid) started without the Unitree messages" \
                "scripts/b2 restart dash (the panel must be started by scripts/b2)"
            return
        fi
        chk unitree_env "$label" true "dashboard has the Unitree messages" ""
        return
    fi
    chk unitree_env "$label" true "installed ($prefix)" ""
}
emit_checks() {
    local off hint radar_hint
    local not_probed="run scripts/b2 check"
    read_probe || :
    # --- pc4 over ssh
    if ! probe_fresh; then
        chk ssh_pc4 "pc4 reachable over ssh" null "not probed${PROBE_T1:+ (last $(( $(now) - PROBE_T1 )) s ago)}" "$not_probed"
        chk pc4_guard "RIGSA guard on pc4 (mirror)" null "not probed" "$not_probed"
        chk radar_process "radar process on pc4" null "not probed" "$not_probed"
        chk clock_offset_pc4 "pc4 clock offset (s)" null "" "$not_probed"
    elif [ -z "$PROBE_CLOCK" ]; then
        chk ssh_pc4 "pc4 reachable over ssh" false "${PROBE_NOISE:-ssh exit $PROBE_RC}" "$(ssh_hint)"
        chk pc4_guard "RIGSA guard on pc4 (mirror)" null "unknown: pc4 unreachable" "fix ssh first"
        chk radar_process "radar process on pc4" null "unknown: pc4 unreachable" "fix ssh first"
        chk clock_offset_pc4 "pc4 clock offset (s)" null "" "fix ssh first"
    else
        chk ssh_pc4 "pc4 reachable over ssh" true "$B2_SSH ($((PROBE_T1 - PROBE_T0)) s)" ""
        if [ "$PROBE_GUARD" = ok ]; then
            chk pc4_guard "RIGSA guard on pc4 (mirror)" true "$PROBE_GUARD_MSG" ""
        elif [ "$PROBE_GUARD" = fail ]; then
            case $PROBE_GUARD_MSG in
                *in-person*) radar_hint="in-person test: set RADAR_ALLOW_IN_TEST=1 in local.env only if RIGSA agreed; never bypass the guard" ;;
                *) radar_hint="ask RIGSA to select the read-only mirror (~/sdk/entorno.sh); the radar must not run until then" ;;
            esac
            chk pc4_guard "RIGSA guard on pc4 (mirror)" false "$PROBE_GUARD_MSG" "$radar_hint"
        else
            chk pc4_guard "RIGSA guard on pc4 (mirror)" null "pc4 gave no guard answer" "$not_probed"
        fi
        if [ "$PROBE_RADAR" = running ]; then
            chk radar_process "radar process on pc4" true "running (CLUTTER_REMOVAL=$CLUTTER_REMOVAL when started)" ""
        elif [ "$PROBE_GUARD" = fail ]; then
            chk radar_process "radar process on pc4" false "not started: the pc4 guard refused it" "see the RIGSA guard line above"
        else
            chk radar_process "radar process on pc4" false "${PROBE_RADAR_INFO:-not running}" \
                "scripts/b2 restart radar; the reason is in scripts/b2 logs radar"
        fi
        off=$PROBE_OFFSET
        if (( off > 5 || off < -5 )); then
            hint="pc4 clock is $(( off / 3600 )) h off: harmless while clouds are restamped on receive (RADAR_KEEP_STAMP=0), bags carry operator time"
            [ "$RADAR_KEEP_STAMP" != 1 ] || hint="pc4 clock is off and RADAR_KEEP_STAMP=1 keeps its stamps: set RADAR_KEEP_STAMP=0"
            chk clock_offset_pc4 "pc4 clock offset (s)" false "$off" "$hint"
        else
            chk clock_offset_pc4 "pc4 clock offset (s)" true "$off" ""
        fi
    fi
    # --- local link
    if b2_pid_alive "$STATE/tunnel.pid"; then
        chk tunnel "ssh tunnel to pc4" true "127.0.0.1:$B2_LOCAL_PORT -> pc4 zenoh bridge" ""
    else
        chk tunnel "ssh tunnel to pc4" false "not running" "scripts/b2 restart link (needs an open RIGSA window); scripts/b2 logs link"
    fi
    if b2_pid_alive "$STATE/bridge.pid"; then
        chk bridge "local zenoh bridge (read-only)" true "domain $BRIDGE_DOMAIN, receive only" ""
    else
        chk bridge "local zenoh bridge (read-only)" false "not running" "scripts/b2 restart link; scripts/b2 logs link"
    fi
    emit_unitree_check
}
emit_report() {
    local p
    printf 'managed\0%s\0' "$(managed_session && echo true || echo false)"
    for p in radar link dash marker rec supervisor; do
        part_status "$p"
        printf 'part\0%s\0%s\0%s\0%s\0%s\0' "$p" "$P_STATE" "$P_SINCE" "$P_RESTARTS" "$P_ERR"
    done
    emit_checks
    for p in CLUTTER_REMOVAL POSE_OFFSET_S RADAR_ALLOW_IN_TEST RADAR_KEEP_STAMP RADAR_MOUNT B2_SSH DASH_ARGS; do
        printf 'setting\0%s\0%s\0' "$p" "${!p}"
    done
}
render() {     # json | status | check
    emit_report | python3 "$RIGSA_REPO/scripts/b2_report.py" "$1" "${REQUIRED_CHECKS[@]}"
}

check_settings() {
    case $CLUTTER_REMOVAL in false|true|auto) ;; *) die "CLUTTER_REMOVAL must be false, true or auto" ;; esac
    [[ "$POSE_OFFSET_S" =~ $NUM_RE ]] || die "POSE_OFFSET_S must be a number of seconds"
}

# ---- up / restart / check / logs / set
up_terminated() {   # TERM (the panel timed out or closed): stop what this up started, in a process of its own
    trap '' TERM
    request_stop
    setsid -f bash "$SESSION_SH" --b2 down >> "$LOG_DIR/session_down.log" 2>&1 9>&- < /dev/null
    exit 143
}

cmd_up() {
    local -a dash_args=()
    case "${1:-}" in
        '') ;;
        --no-panel) dash_args=(panel:=false) ;;
        *) die "up: unknown option '$1' (up [--no-panel])" ;;
    esac
    check_settings
    require_idle "${dash_args[@]}"
    trap up_terminated TERM
    touch "$STATE/managed"

    say "checking pc4 ($B2_SSH) ..."
    probe_pc4
    read_probe
    if ! probe_reached; then
        rm -f "$STATE/managed"
        die "cannot reach pc4: ${PROBE_NOISE:-ssh exit $PROBE_RC}"$'\n'"  -> $(ssh_hint)"
    fi
    if [ "$PROBE_GUARD" = fail ]; then
        say "RIGSA guard on pc4: $PROBE_GUARD_MSG"
        say "the radar is not started (the guard is never bypassed); the link and dashboard still start"
        rec_set radar failed "$PROBE_GUARD_MSG"
    else
        say "starting the radar on pc4 (CLUTTER_REMOVAL=$CLUTTER_REMOVAL) ..."
        radar_bring_up || say "warning: the radar did not start: $RADAR_ERR (the supervisor keeps retrying)"
    fi

    say "starting the link (scripts/run_remote_b2.sh) ..."
    if link_up; then
        grep -E '^\[remote-b2\] (pose|radar mount|tunnel)' "$LOG_DIR/session_link.log"
    else
        show_log link 20
        abort_start "the link failed: $LINK_ERR"
    fi
    start_dash "${dash_args[@]}"
    wait_dash || abort_start "session not started"
    start_marker || abort_start "cannot start the scene marker"
    case $(wait_log marker '^Marking on' 15; echo $?) in
        0) ;;
        *) show_log marker; say "warning: the scene marker did not start; marks won't work" ;;
    esac
    unitree_import_test
    launch supervisor no_env bash "$SESSION_SH" --b2 __supervise
    probe_pc4
    say "session running; the supervisor restarts the link and the radar when they stop."
    echo
    render check
}

cmd_restart() {   # radar | link | dash | all [up options]
    local what=${1:-}
    [ $# -eq 0 ] || shift
    case $what in
        all)
            cmd_stop || :
            cmd_up "$@"
            return ;;
        radar|link|dash) ;;
        *) die "restart needs radar, link, dash or all" ;;
    esac
    check_settings
    case $what in
        radar)
            managed_session || die "no managed session is running: scripts/b2 up"
            rec_reset radar
            say "restarting the radar on pc4 (CLUTTER_REMOVAL=$CLUTTER_REMOVAL) ..."
            radar_bring_up || die "the radar did not start: $RADAR_ERR"
            say "radar restarted" ;;
        link)
            rec_reset link
            stop_part link 20
            say "restarting the link ..."
            if link_up; then say "link restarted"; else show_log link 20; rec_set link reconnecting "$LINK_ERR"; die "the link did not start: $LINK_ERR"; fi ;;
        dash)
            alive link || die "the link is not running: scripts/b2 restart link"
            stop_dash
            start_dash
            wait_dash || die "the dashboard did not start" ;;
    esac
}

cmd_check() {
    mkdir -p "$STATE" || die "cannot create $STATE"
    probe_pc4
    unitree_import_test
    render check
}

cmd_logs() {
    local part=${1:-} f
    case $part in
        radar)
            pc4_ssh --managed-logs || die "could not read the radar log from pc4" ;;
        link)
            [ -f "$LOG_DIR/session_link.log" ] || die "no link log yet"
            tail -n 40 "$LOG_DIR/session_link.log"
            for f in tunnel bridge tap relay radar mount; do
                [ -f "$LOG_DIR/remote_b2_$f.log" ] || continue
                echo "--- remote_b2_$f.log"
                tail -n 10 "$LOG_DIR/remote_b2_$f.log"
            done ;;
        dash|marker|rec|raw|supervisor)
            [ -f "$LOG_DIR/session_$part.log" ] || die "no $part log yet"
            tail -n 80 "$LOG_DIR/session_$part.log" ;;
        *) die "logs needs radar, link, dash, marker, rec or supervisor" ;;
    esac
}

cmd_set() {   # KEY VALUE ...: change the settings of the next up/restart in local.env
    [ $# -ge 2 ] && [ $(($# % 2)) = 0 ] || die "usage: scripts/b2 set KEY VALUE [KEY VALUE ...]"
    python3 "$RIGSA_REPO/scripts/b2_settings.py" "$RIGSA_REPO/local.env" "$@" || exit 1
    say "saved; CLUTTER_REMOVAL applies on scripts/b2 restart radar, POSE_OFFSET_S on scripts/b2 restart dash"
}

# ---- supervisor
supervise_part() {   # link | radar: restart it with backoff when it is gone
    local p=$1 st=0 t out rc delay
    local -a backoff
    read -r -a backoff <<< "$B2_BACKOFF_S"
    t=$(now)
    rec_read "$p"
    part_alive "$p" || st=$?
    if [ $st = 0 ]; then
        if [ "$R_STATE" != running ]; then
            R_SINCE=$t
            rec_write "$p" running "$t" "$R_RESTARTS" "$R_FAILS" 0 "$R_ERR"
        elif [ "$R_FAILS" != 0 ] && [ -n "$PART_SINCE" ] && (( t - PART_SINCE >= B2_STABLE_S )); then
            rec_write "$p" running "$R_SINCE" "$R_RESTARTS" 0 0 "$R_ERR"
        fi
        return
    fi
    if [ $st = 2 ]; then   # pc4 cannot be asked: nothing to restart, say why
        if [ "$p" = radar ] && [ -n "$PROBE_T1" ] && [ "$R_STATE" != reconnecting ]; then
            rec_set radar reconnecting "pc4 unreachable: ${PROBE_NOISE:-ssh exit $PROBE_RC}"
        fi
        return
    fi
    if [ "$p" = radar ] && [ "$PROBE_GUARD" = fail ]; then   # the guard is not transient: never retry
        [ "$R_STATE" = failed ] || { slog "radar: RIGSA guard refuses it ($PROBE_GUARD_MSG); not retrying"; R_SINCE=$t; }
        rec_write radar failed "$R_SINCE" "$R_RESTARTS" "$R_FAILS" 0 "$PROBE_GUARD_MSG"
        return
    fi
    delay=${backoff[$(( R_FAILS < ${#backoff[@]} ? R_FAILS : ${#backoff[@]} - 1 ))]}
    if [ "$R_NEXT" = 0 ] || [ "$R_STATE" = running ]; then   # just noticed: wait before the first restart
        out=
        if [ "$R_STATE" = running ] || [[ "$R_ERR" == "pc4 unreachable"* ]]; then   # its own last words, else what we knew
            [ "$p" != link ] || out=$(log_error link)
            [ "$p" != radar ] || out=$PROBE_RADAR_INFO
        fi
        out=${out:-${R_ERR:-$p stopped}}
        slog "$p: stopped ($out); restarting in $delay s"
        rec_write "$p" reconnecting "$t" "$R_RESTARTS" "$R_FAILS" "$((t + delay))" "$out"
        return
    fi
    (( t >= R_NEXT )) || return 0
    out=$(bash "$SESSION_SH" --b2 __recover "$p" 2>&1)
    rc=$?
    [ $rc != 75 ] || return 0                      # busy or stopping: ask again next tick
    rec_read "$p"
    if [ $rc = 76 ]; then                          # came back by itself or by an operator restart: no restart to count
        slog "$p: running again; nothing to restart"
        rec_write "$p" running "$(now)" "$R_RESTARTS" "$R_FAILS" 0 "$R_ERR"
        return 0
    fi
    R_RESTARTS=$((R_RESTARTS + 1)) R_FAILS=$((R_FAILS + 1))
    if [ $rc = 0 ]; then
        slog "$p: restarted (restart $R_RESTARTS)"
        rec_write "$p" running "$(now)" "$R_RESTARTS" "$R_FAILS" 0 "$R_ERR"
    else
        out=$(last_error "$out")
        delay=${backoff[$(( R_FAILS < ${#backoff[@]} ? R_FAILS : ${#backoff[@]} - 1 ))]}
        slog "$p: restart failed ($out); next try in $delay s"
        rec_write "$p" reconnecting "$t" "$R_RESTARTS" "$R_FAILS" "$(( $(now) + delay ))" "$out"
    fi
}
slog() { printf '%s [supervisor] %s\n' "$(date +%H:%M:%S)" "$*"; }
supervise() {
    local last_probe=0 p
    slog "started: pc4 probe every $PC4_PROBE_S s, restart delays $B2_BACKOFF_S s"
    while [ ! -e "$STATE/stopping" ] && managed_session; do
        if (( $(now) - last_probe >= PC4_PROBE_S )); then
            probe_pc4
            last_probe=$(now)
        fi
        read_probe || :
        for p in link radar; do
            [ ! -e "$STATE/stopping" ] || break
            supervise_part "$p"
        done
        sleep "$B2_TICK_S"
    done
    slog "stopped"
}
cmd_recover() {   # PART: one restart for the supervisor, under the session lock; 75 = not now, 76 = it is running again
    mkdir -p "$STATE"
    exec 9> "$STATE/lock" || exit 75
    flock -n 9 || exit 75
    { [ ! -e "$STATE/stopping" ] && managed_session; } || exit 75
    case ${1:-} in
        link)
            alive link && exit 76
            stop_part link 20
            link_up || { echo "ERROR: $LINK_ERR"; exit 1; } ;;
        radar)   # the supervisor's probe may be older than a restart that just finished
            probe_pc4
            read_probe && [ "$PROBE_RADAR" = running ] && exit 76
            radar_start || { echo "ERROR: $RADAR_ERR"; exit 1; }
            probe_pc4 ;;
        *) die "__recover needs link or radar" ;;
    esac
}
