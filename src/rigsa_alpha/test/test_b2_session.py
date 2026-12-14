"""scripts/b2 and scripts/b2_session.sh with stand-in parts: up/down/status/restart, supervisor,
process groups, clean stops, scenes and marks.

The link, ros2 (launch / bag record), ssh to pc4 (a fake pc4 running run_pc4_radar.sh's managed
protocol) and the scene marker are small fakes in a temporary copy of the repo, so no robot, DDS,
network or ROS graph is involved. The fake recorder writes metadata.yaml only on SIGINT, like
rosbag2 closing a bag; SIGTERM/SIGKILL leave the bag unfinished.
"""
import fcntl
import importlib.util
import json
import os
import shlex
import shutil
import signal
import subprocess
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.normpath(os.path.join(HERE, '..', '..', '..', 'scripts'))
SCRIPT = os.path.join(SCRIPTS, 'b2_session.sh')
REAL_PC4 = os.path.join(SCRIPTS, 'run_pc4_radar.sh')
COPIED = ('b2', 'b2_common.sh', 'b2_control.sh', 'b2_session.sh', 'b2_report.py', 'b2_settings.py')
REQUIRED = ['ssh_pc4', 'pc4_guard', 'radar_process', 'tunnel', 'bridge', 'unitree_env']

pytestmark = pytest.mark.skipif(
    not (os.path.isfile(SCRIPT) and os.path.isfile('/opt/ros/humble/setup.bash')
         and os.path.isdir('/proc') and shutil.which('pgrep') and shutil.which('bash')),
    reason='needs the repo scripts, ROS 2 Humble, Linux /proc and pgrep')

FAKE_LINK = r'''#!/bin/bash
# a child that ignores SIGINT, like the real link's background processes; its command line names
# the repo, so a leftover shows up. HOME/link_mode makes it refuse to start, like a closed window.
source "$(dirname "$0")/b2_common.sh"
echo "$$" >> "$HOME/link_starts"
[ ! -f "$HOME/link_mode" ] || { echo "ERROR: $(cat "$HOME/link_mode")"; exit 1; }
bash "$(dirname "$0")/link_child.sh" &
child=$!
if [ "${1:-}" = --managed ]; then
    b2_write_pid "$2/tunnel.pid" "$child"
    b2_write_pid "$2/bridge.pid" "$child"
fi
trap 'kill -TERM $child 2>/dev/null; echo "[remote-b2] stopped"' EXIT
trap 'exit 130' INT TERM
echo "[remote-b2] pose: map -> base_link on ROS_DOMAIN_ID=7"
echo "[remote-b2] Running. (fake)"
while true; do sleep 0.2; done
'''

FAKE_ROS2 = r'''#!/bin/bash
case "$1 $2" in
    "launch rigsa_alpha")
        [ -n "${FAKE_DASH_FAIL:-}" ] && { echo "fake dashboard failure"; exit 1; }
        printf '%s\n' "$@" > "$HOME/dash.args"
        env | grep '^AMENT_PREFIX_PATH=' > "$HOME/dash.env"
        echo "Detector parameters: fake=1"
        while [ -f "$HOME/dash_hold" ]; do sleep 0.1; done
        echo "Detector ready without a map (fake)"
        while true; do sleep 0.1; done ;;
    "bag record")
        shift 2
        [ "$1" = -o ] || exit 2
        out=$2
        shift 2
        if [ -n "${FAKE_REC_FAIL:-}" ] && [ "$1" = /radar/live_points ]; then
            for i in {1..100}; do
                compgen -G "$BAG_DIR/raw/*/topics" >/dev/null && exit 1
                sleep 0.02
            done
            exit 2
        fi
        mkdir -p "$out"
        trap 'echo "closed on SIGINT" > "$out/metadata.yaml"; exit 0' INT
        printf '%s\n' "$@" > "$out/topics"
        echo "Subscribed to topic '/radar/live_points'"
        while true; do sleep 0.1; done ;;
esac
exit 2
'''

FAKE_MARKER = '''import sys
print('Marking on /scene_mark (fake)')
for line in sys.stdin:
    print('00:00:00  ' + line.strip())
'''

# ssh to pc4: runs the remote command here, with the script on stdin, in a pc4 whose state lives in
# HOME/pc4 (see FAKE_PC4). HOME/ssh_down holds the error of an unreachable pc4.
FAKE_SSH = r'''#!/bin/bash
echo "$(date +%s.%N) $*" >> "$HOME/ssh.log"
if [ -f "$HOME/ssh_down" ]; then cat "$HOME/ssh_down" >&2; exit 255; fi
while [ $# -gt 0 ]; do
    case $1 in -o|-L|-p|-i) shift 2 ;; -*) shift ;; *) break ;; esac
done
shift
exec bash -c "$*"
'''

FAKE_PC4 = r'''#!/bin/bash
# the managed protocol of run_pc4_radar.sh over a stand-in radar process
S=$HOME/pc4
mkdir -p "$S"
skew=$(cat "$S/skew" 2>/dev/null || echo 0)
alive() {
    local stat
    read -r pid since 2>/dev/null < "$S/radar.pid" &&
        read -r stat 2>/dev/null < "/proc/$pid/stat" &&
        [[ "${stat##*) }" != [ZXx]\ * ]]
}
# HOME/pc4/lie_count: the next N status probes say "stopped" although the radar runs (a probe that
# lands between a restart's stop and start)
lie() {
    [ -s "$S/lie_count" ] || return 1
    n=$(cat "$S/lie_count")
    echo $((n - 1)) > "$S/lie_count"
    [ "$n" -gt 0 ]
}
case "$1" in
    --managed-status)
        printf 'B2_PC4\tclock\t%s\n' "$(( $(date +%s) + skew ))"
        if [ -f "$S/guard_fail" ]; then printf 'B2_PC4\tguard-fail\t%s\n' "$(cat "$S/guard_fail")"
        else printf 'B2_PC4\tguard-ok\tRIGSA mirror, domain 42 on lo\n'; fi
        if alive && ! lie; then printf 'B2_PC4\tradar-running\t%s\n' "$since"
        else printf 'B2_PC4\tradar-stopped\t%s\n' "$(tail -n 1 "$S/radar.log" 2>/dev/null)"; fi ;;
    --managed-start)
        [ ! -f "$S/guard_fail" ] || { echo "ERROR: $(cat "$S/guard_fail")" >&2; exit 1; }
        if [ -f "$S/start_fail" ]; then
            echo "[pc4-radar] FAIL $(cat "$S/start_fail")"
            echo "ERROR: 1 problem(s) above; nothing started" >&2
            exit 1
        fi
        alive && { echo "[pc4-radar] managed radar already running"; exit 0; }
        printf 'CLUTTER_REMOVAL=%s\nPC4_REPO=%s\nUNITREE_SETUP=%s\n' \
            "$CLUTTER_REMOVAL" "$PC4_REPO" "$UNITREE_SETUP" > "$S/radar.env"
        echo "radar driver up, clutter removal: $CLUTTER_REMOVAL" > "$S/radar.log"
        ( exec -a "fake_radar_driver $HOME" sleep 600 ) < /dev/null > /dev/null 2>&1 &
        echo "$! $(( $(date +%s) + skew ))" > "$S/radar.pid"
        disown ;;
    --managed-stop)
        if alive; then
            kill "$pid" 2>/dev/null
            for i in {1..100}; do
                alive || break
                sleep 0.01
            done
            alive && { echo "ERROR: managed radar did not stop" >&2; exit 1; }
        fi
        rm -f "$S/radar.pid"
        echo "[pc4-radar] managed radar stopped" ;;
    --managed-logs) cat "$S/radar.log" ;;
    *) echo "unexpected action $1" >&2; exit 2 ;;
esac
'''

FAKE_UNITREE_SETUP = '''export AMENT_PREFIX_PATH="{ws}/install/unitree_go:${{AMENT_PREFIX_PATH:-}}"
export PYTHONPATH="{ws}/py:${{PYTHONPATH:-}}"
'''


def write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='\n') as f:
        f.write(text)
    os.chmod(path, mode)


def ours(root):
    """Processes whose command line mentions the temporary repo."""
    out = subprocess.run(['pgrep', '-a', '-f', str(root)], capture_output=True, text=True)
    return [line for line in out.stdout.splitlines() if 'pgrep' not in line]


@pytest.fixture
def session(tmp_path):
    repo = tmp_path / 'repo'
    script = repo / 'scripts' / 'b2_session.sh'
    for name in COPIED:
        write(str(repo / 'scripts' / name), open(os.path.join(SCRIPTS, name)).read(), 0o755)
    write(str(repo / 'scripts' / 'run_pc4_radar.sh'), FAKE_PC4, 0o755)
    write(str(repo / 'fakebin' / 'ssh'), FAKE_SSH, 0o755)
    ws = tmp_path / 'remote' / 'unitree_ws'
    write(str(ws / 'install' / 'setup.bash'), FAKE_UNITREE_SETUP.format(ws=ws))
    write(str(ws / 'py' / 'unitree_go' / '__init__.py'), '')
    write(str(ws / 'py' / 'unitree_go' / 'msg.py'), 'class SportModeState: pass\n')
    config = os.path.join(HERE, '..', 'rigsa_alpha', 'field_recording.py')
    write(str(repo / 'src' / 'rigsa_alpha' / 'rigsa_alpha' / 'field_recording.py'),
          open(config, encoding='utf-8').read())
    write(str(repo / 'scripts' / 'run_remote_b2.sh'), FAKE_LINK, 0o755)
    write(str(repo / 'scripts' / 'link_child.sh'), 'while true; do sleep 0.2; done\n')
    write(str(repo / 'fakebin' / 'ros2'), FAKE_ROS2, 0o755)
    write(str(repo / 'install' / 'setup.bash'), f'export PATH="{repo}/fakebin:$PATH"\n')
    write(str(repo / 'install' / 'rigsa_alpha' / 'share' / 'rigsa_alpha' / 'launch'
              / 'real_b2.launch.py'), '')
    write(str(repo / 'src' / 'rigsa_alpha' / 'tools' / 'scene_mark.py'), FAKE_MARKER)
    env = {k: v for k, v in os.environ.items() if k not in ('DISPLAY', 'CLUTTER_REMOVAL')}
    env['PATH'] = f'{repo}/fakebin:{env["PATH"]}'
    bag_root = tmp_path / 'bags with spaces'
    env.update(HOME=str(tmp_path), BAG_DIR=str(bag_root),
               RIGSA_REMOTE_DIR=str(tmp_path / 'remote'), LINK_WAIT_S='10',
               B2_TICK_S='0.2', PC4_PROBE_S='1', B2_SSH='tester@pc4.invalid')

    def run(*args, **extra):
        return subprocess.run([str(script), *args], env=dict(env, **extra),
                              capture_output=True, text=True, timeout=90)

    def b2(*args, **extra):
        return subprocess.run([str(repo / 'scripts' / 'b2'), *args], env=dict(env, **extra),
                              capture_output=True, text=True, timeout=90)

    def status(**extra):
        result = b2('status', '--json', **extra)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    def wait_for(predicate, seconds=20):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            report = status()
            if predicate(report):
                return report
            time.sleep(0.2)
        raise AssertionError(f'condition not met in {seconds} s: {json.dumps(report, indent=1)}')

    def popen(*args):
        return subprocess.Popen([str(repo / 'scripts' / 'b2'), *args], env=env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                start_new_session=True)   # its own group, like the panel's

    run.repo, run.bags, run.log, run.home = repo, bag_root, repo / 'log', tmp_path
    run.b2, run.status, run.wait_for, run.popen = b2, status, wait_for, popen
    run.write = lambda name, text: write(str(tmp_path / name), text)
    yield run
    b2('down')
    for line in ours(tmp_path):
        subprocess.run(['kill', '-KILL', line.split()[0]])


@pytest.mark.parametrize('command', ['--help', 'status'])
def test_read_only_command_works_without_a_log_directory(tmp_path, command):
    logs = tmp_path / 'missing' / 'log'
    result = subprocess.run(['bash', SCRIPT, command],
                            env=dict(os.environ, LOG_DIR=str(logs)),
                            capture_output=True, text=True, timeout=5)

    assert result.returncode == 0, result.stderr
    assert not logs.exists()
    assert ('scripts/b2_session.sh start' if command == '--help' else 'link    stopped'
            ) in result.stdout


def bags(run):
    return sorted(p for p in run.bags.iterdir() if p.is_dir())


def test_stop_closes_the_recording_with_sigint_and_leaves_nothing_running(session):
    # Arrange
    assert session('start').returncode == 0
    assert session('rec', 'scene1').returncode == 0
    # Act
    stop = session('stop')
    # Assert: the recorder got SIGINT (bag closed), and no part or child is left
    assert stop.returncode == 0, stop.stdout + stop.stderr
    assert 'nothing left running' in stop.stdout
    [bag] = bags(session)
    assert bag.name.endswith('_scene1')
    assert (bag / 'metadata.yaml').read_text().strip() == 'closed on SIGINT'
    assert {'/sportmodestate', '/b2/base_velocity'} <= set((bag / 'topics').read_text().split())
    command = next(line.split(': ', 1)[1] for line in stop.stdout.splitlines()
                   if 'check it now:' in line)
    assert shlex.split(command) == [
        'python3', 'src/rigsa_alpha/tools/check_bag.py', str(bag)]
    assert ours(session.repo) == []


def test_main_recorder_startup_failure_also_flushes_raw_recording(session):
    assert session('start').returncode == 0
    failed = session('rec', 'broken', FAKE_REC_FAIL='1', RECORD_RAW_STATE='1')
    assert failed.returncode == 1
    assert 'the recorder stopped' in failed.stderr
    [raw] = (session.bags / 'raw').iterdir()
    assert (raw / 'metadata.yaml').read_text().strip() == 'closed on SIGINT'
    assert 'raw     stopped' in session('status').stdout


def test_a_new_scene_closes_the_previous_recording(session):
    # Arrange
    session('start')
    session('rec', 'first')
    time.sleep(1.1)              # bag names carry the second
    # Act
    second = session('rec', 'second')
    # Assert: the first bag is finished while the second is still recording
    assert second.returncode == 0
    first_bag, second_bag = bags(session)
    assert first_bag.name.endswith('_first') and second_bag.name.endswith('_second')
    assert (first_bag / 'metadata.yaml').exists()
    assert not (second_bag / 'metadata.yaml').exists()
    assert 'recording closed' in second.stdout


def test_marks_reach_the_marker_in_order(session):
    # Arrange
    session('start')
    session('rec', 'walk')
    # Act
    session('mark', '1')
    session('mark', 's', '2', '0.5')
    # Assert: the scene note from rec, then the two marks, as typed lines
    lines = (session.log / 'session_marker.log').read_text().splitlines()
    assert [line.split('  ', 1)[1] for line in lines[1:]] == ['scene walk', '1', 's 2 0.5']


def test_start_refuses_a_second_session(session):
    # Arrange
    session('start')
    # Act
    again = session('start')
    # Assert
    assert again.returncode == 1
    assert 'a session is running' in again.stderr


def test_start_refuses_to_run_next_to_hand_started_parts(session, tmp_path):
    # Arrange: a recorder someone started by hand (its command line names ros2 bag record)
    stray = subprocess.Popen(['bash', '-c', f'exec -a "ros2 bag record {tmp_path}" sleep 30'])
    try:
        time.sleep(0.3)
        # Act
        start = session('start')
    finally:
        stray.kill()
        stray.wait()
    # Assert: refused before starting anything
    assert start.returncode == 1
    assert 'already running outside a session' in start.stderr
    assert not (session.log / 'session_link.log').exists()


def test_a_failed_startup_stops_the_parts_it_already_started(session):
    # Act: the link comes up, the dashboard dies at once
    start = session('start', FAKE_DASH_FAIL='1')
    # Assert
    assert start.returncode == 1
    assert 'the dashboard stopped during startup' in start.stdout
    assert ours(session.repo) == []
    status = session('status').stdout
    assert 'link    stopped' in status and 'dash    stopped' in status


# ---- scripts/b2: managed session (pc4 radar, checks, supervisor, status JSON)

def ssh_actions(run):
    """(time, remote command) of every ssh call the scripts made."""
    path = run.home / 'ssh.log'
    if not path.exists():
        return []
    return [(float(line.split(' ', 1)[0]), line.split(' ', 1)[1])
            for line in path.read_text().splitlines()]


def pc4_starts(run):
    return [t for t, cmd in ssh_actions(run) if cmd.endswith('--managed-start')]


def checks(report):
    return {c['id']: c for c in report['checks']}


def radar_env(run):
    """What the fake pc4 radar was started with."""
    lines = (run.home / 'pc4' / 'radar.env').read_text().splitlines()
    return dict(line.split('=', 1) for line in lines)


def radar_pid(run):
    pid, _ = (run.home / 'pc4' / 'radar.pid').read_text().split()
    return int(pid)


def pid_alive(pid):
    try:
        with open(f'/proc/{pid}/stat', 'rb') as stat:
            # The command name can contain spaces and parentheses.
            state = stat.read().rsplit(b') ', 1)[1].split(b' ', 1)[0]
    except (FileNotFoundError, ProcessLookupError):
        return False
    return state not in (b'Z', b'X', b'x')


def test_up_starts_everything_and_prints_a_green_checklist(session):
    # Act
    up = session.b2('up')
    # Assert
    assert up.returncode == 0, up.stdout + up.stderr
    assert '[OK  ] pc4 reachable over ssh' in up.stdout
    assert 'FAIL' not in up.stdout
    report = session.status()
    assert {name: part['state'] for name, part in report['parts'].items()} == {
        'radar': 'running', 'link': 'running', 'dash': 'running', 'marker': 'running',
        'rec': 'stopped', 'supervisor': 'running'}
    assert all(ok['ok'] is True for ok in report['checks'])
    # the radar was started with the configured clutter removal, over a non-interactive ssh
    [(_, start)] = [a for a in ssh_actions(session) if a[1].endswith('--managed-start')][:1]
    assert "CLUTTER_REMOVAL='false'" in start and 'bash -s -- --managed-start' in start
    assert radar_env(session)['CLUTTER_REMOVAL'] == 'false'


def test_status_json_has_the_documented_shape(session):
    session.b2('up')
    # Act
    report = session.status()
    # Assert
    assert set(report) == {'time', 'managed', 'parts', 'checks', 'settings'}
    assert report['managed'] is True
    assert abs(report['time'] - time.time()) < 30 and isinstance(report['time'], int)
    assert list(report['parts']) == ['radar', 'link', 'dash', 'marker', 'rec', 'supervisor']
    for part in report['parts'].values():
        assert set(part) == {'state', 'since', 'restarts', 'last_error'}
        assert part['state'] in {'running', 'stopped', 'failed', 'reconnecting', 'starting'}
        assert isinstance(part['restarts'], int)
    for name in ('radar', 'link', 'dash', 'marker', 'supervisor'):
        assert isinstance(report['parts'][name]['since'], int)
        assert abs(report['parts'][name]['since'] - report['time']) < 120
    assert report['parts']['rec']['since'] is None and report['parts']['rec']['last_error'] is None
    ids = [c['id'] for c in report['checks']]
    assert set(REQUIRED + ['clock_offset_pc4']) <= set(ids)
    for check in report['checks']:
        assert set(check) == {'id', 'label', 'ok', 'value', 'hint'}
        assert check['ok'] in (True, False, None)
        assert '\n' not in check['hint']
    assert report['settings']['CLUTTER_REMOVAL'] == 'false'
    assert report['settings']['POSE_OFFSET_S'] == '-0.06'


def test_status_without_a_session_is_all_stopped_and_creates_nothing(session):
    # Act
    report = session.status()
    # Assert
    assert {part['state'] for part in report['parts'].values()} == {'stopped'}
    found = checks(report)
    assert found['tunnel']['ok'] is False and found['bridge']['ok'] is False
    assert found['ssh_pc4']['ok'] is None and found['radar_process']['ok'] is None
    assert not session.log.exists()
    assert ssh_actions(session) == []


def test_settings_in_local_env_reach_the_radar_start_and_the_dashboard(session):
    # Arrange
    (session.repo / 'local.env').write_text('CLUTTER_REMOVAL=auto\nPOSE_OFFSET_S=-0.12\n')
    # Act
    up = session.b2('up')
    # Assert
    assert up.returncode == 0, up.stdout + up.stderr
    assert radar_env(session)['CLUTTER_REMOVAL'] == 'auto'
    args = (session.home / 'dash.args').read_text().split()
    assert 'pose_offset_s:=-0.12' in args
    assert str(session.home / 'remote' / 'unitree_ws' / 'install') in (
        session.home / 'dash.env').read_text()
    report = session.status()
    assert report['settings']['CLUTTER_REMOVAL'] == 'auto'
    assert report['settings']['POSE_OFFSET_S'] == '-0.12'


def test_pc4_settings_reach_pc4_exactly_even_with_spaces_and_quotes(session):
    # Arrange
    (session.repo / 'local.env').write_text(
        "PC4_REPO=\"/home/o'brien/my repo\"\nPC4_UNITREE_SETUP='/opt/unitree $HOME/setup.bash'\n")
    # Act
    up = session.b2('up')
    # Assert: the remote shell saw the literal values
    assert up.returncode == 0, up.stdout + up.stderr
    env = radar_env(session)
    assert env['PC4_REPO'] == "/home/o'brien/my repo"
    assert env['UNITREE_SETUP'] == '/opt/unitree $HOME/setup.bash'


def test_no_panel_starts_the_dashboard_without_the_panel(session):
    assert session.b2('up', '--no-panel').returncode == 0
    assert 'panel:=false' in (session.home / 'dash.args').read_text().split()


def stray_process(tmp_path, name):
    """A process started by hand: its command line names `name` under the temporary directory."""
    stray = subprocess.Popen(['bash', '-c', f'exec -a "{tmp_path}/{name}" sleep 60'])
    time.sleep(0.3)
    return stray


def test_up_without_panel_runs_next_to_the_panel_that_hosts_its_button(session, tmp_path):
    # Arrange: a panel started by hand (ros2 run rigsa_alpha operator_panel), no session
    panel = stray_process(tmp_path, 'ws/lib/rigsa_alpha/operator_panel')
    try:
        # Act: what the panel's Start button runs
        up = session.b2('up', '--no-panel')
    finally:
        panel.kill()
        panel.wait()
    # Assert
    assert up.returncode == 0, up.stdout + up.stderr
    assert 'panel:=false' in (session.home / 'dash.args').read_text().split()
    assert session.status()['managed'] is True


@pytest.mark.parametrize('stray, args', [
    ('ws/lib/rigsa_alpha/operator_panel', ()),             # a second panel next to a panel session
    ('ws/lib/rigsa_alpha/detector', ('--no-panel',)),      # a real duplicate dashboard
    ('ws/lib/rigsa_alpha/event_logger', ('--no-panel',)),
    ('launch/real_b2.launch.py', ('--no-panel',))])
def test_up_still_refuses_a_real_duplicate_session(session, tmp_path, stray, args):
    process = stray_process(tmp_path, stray)
    try:
        up = session.b2('up', *args)
    finally:
        process.kill()
        process.wait()
    assert up.returncode == 1
    assert 'already running outside a session' in up.stderr
    assert not (session.log / 'session_link.log').exists()
    assert ssh_actions(session) == []


def test_status_reports_whether_a_managed_session_exists(session):
    assert session.status()['managed'] is False
    assert session.b2('up', '--no-panel').returncode == 0
    assert session.status()['managed'] is True
    assert session.b2('down').returncode == 0
    assert session.status()['managed'] is False


def test_term_during_up_stops_what_the_partial_start_began(session):
    # Arrange: up has started the radar and the link and waits for the dashboard
    session.write('dash_hold', '')
    up = session.popen('up')
    session.wait_for(lambda r: r['parts']['link']['state'] == 'running', seconds=30)
    deadline = time.monotonic() + 30
    while not (session.home / 'dash.args').exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert (session.home / 'pc4' / 'radar.pid').exists()
    # Act: the panel's timeout (or closing) signals the command's group
    os.killpg(up.pid, signal.SIGTERM)
    up.wait(timeout=30)
    # Assert: the cleanup runs on its own and leaves nothing behind
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and (
            ours(session.repo) or (session.home / 'pc4' / 'radar.pid').exists()):
        time.sleep(0.3)
    assert ours(session.repo) == [] and ours(session.home) == []
    assert not (session.home / 'pc4' / 'radar.pid').exists()
    report = session.status()
    assert report['managed'] is False
    assert {part['state'] for part in report['parts'].values()} == {'stopped'}


def test_a_second_up_is_refused(session):
    session.b2('up')
    again = session.b2('up')
    assert again.returncode == 1
    assert 'a session is running' in again.stderr


def test_down_closes_the_recording_first_then_stops_everything_and_the_pc4_radar(session):
    # Arrange
    assert session.b2('up').returncode == 0
    assert session('rec', 'scene1').returncode == 0
    radar = radar_pid(session)
    # Act
    down = session.b2('down')
    # Assert
    assert down.returncode == 0, down.stdout + down.stderr
    assert down.stdout.index('recording closed') < down.stdout.index('nothing left running')
    [bag] = bags(session)
    assert (bag / 'metadata.yaml').read_text().strip() == 'closed on SIGINT'
    assert ssh_actions(session)[-1][1].endswith('--managed-stop')
    assert not pid_alive(radar)
    assert ours(session.repo) == [] and ours(session.home) == []
    assert {part['state'] for part in session.status()['parts'].values()} == {'stopped'}


def test_down_reports_a_radar_it_could_not_stop_and_a_second_down_finishes_the_job(session):
    # Arrange
    session.b2('up')
    radar = radar_pid(session)
    session.write('ssh_down', 'ssh: connect to host pc4 port 22: Connection timed out')
    # Act
    first = session.b2('down')
    # Assert: the local parts are gone, the radar is reported and still there
    assert first.returncode == 1
    assert 'could not stop the radar on pc4' in first.stdout
    assert pid_alive(radar)
    parts = session.status()['parts']
    assert {p['state'] for n, p in parts.items() if n != 'radar'} == {'stopped'}
    # Act: the window is back
    os.unlink(session.home / 'ssh_down')
    second = session.b2('down')
    assert second.returncode == 0, second.stdout
    assert not pid_alive(radar)


def test_down_with_nothing_running_is_quiet_and_successful(session):
    down = session.b2('down')
    assert down.returncode == 0
    assert 'nothing left running' in down.stdout


def test_restart_radar_applies_the_new_clutter_setting(session):
    # Arrange
    session.b2('up')
    first = radar_pid(session)
    saved = session.b2('set', 'CLUTTER_REMOVAL', 'auto')
    assert saved.returncode == 0, saved.stderr
    # Act
    restart = session.b2('restart', 'radar')
    # Assert
    assert restart.returncode == 0, restart.stdout + restart.stderr
    assert radar_pid(session) != first and not pid_alive(first)
    assert radar_env(session)['CLUTTER_REMOVAL'] == 'auto'
    assert session.status()['parts']['radar']['state'] == 'running'


def test_restart_dash_passes_the_pose_offset_and_keeps_the_link(session):
    # Arrange
    session.b2('up')
    link = (session.log / 'session' / 'link.pid').read_text()
    session.b2('set', 'POSE_OFFSET_S', '-0.2')
    # Act
    restart = session.b2('restart', 'dash')
    # Assert
    assert restart.returncode == 0, restart.stdout + restart.stderr
    assert 'pose_offset_s:=-0.2' in (session.home / 'dash.args').read_text().split()
    assert (session.log / 'session' / 'link.pid').read_text() == link
    assert session.status()['parts']['dash']['state'] == 'running'


def test_restart_link_replaces_the_link_processes(session):
    session.b2('up')
    before = (session.log / 'session' / 'tunnel.pid').read_text()
    restart = session.b2('restart', 'link')
    assert restart.returncode == 0, restart.stdout + restart.stderr
    assert (session.log / 'session' / 'tunnel.pid').read_text() != before
    assert checks(session.status())['tunnel']['ok'] is True


def test_restart_all_starts_over(session):
    session.b2('up')
    first = radar_pid(session)
    restart = session.b2('restart', 'all')
    assert restart.returncode == 0, restart.stdout + restart.stderr
    assert radar_pid(session) != first
    assert session.status()['parts']['supervisor']['state'] == 'running'


def test_the_legacy_recording_commands_work_in_a_managed_session(session):
    session.b2('up')
    assert session.b2('rec', 'walk').returncode == 0
    assert session.b2('mark', '2').returncode == 0
    assert session.status()['parts']['rec']['state'] == 'running'
    assert session.b2('stop-rec').returncode == 0
    assert session.status()['parts']['rec']['state'] == 'stopped'


def test_pc4_unreachable_aborts_up_before_anything_starts(session):
    # Arrange
    session.write('ssh_down', 'tester@pc4.invalid: Permission denied (publickey).')
    # Act
    up = session.b2('up')
    # Assert
    assert up.returncode == 1
    assert 'cannot reach pc4' in up.stderr and 'ssh key refused' in up.stderr
    assert not (session.log / 'session_link.log').exists()
    assert ours(session.home) == []
    found = checks(session.status())
    assert found['ssh_pc4']['ok'] is False and 'Permission denied' in found['ssh_pc4']['value']
    assert found['ssh_pc4']['hint']


def test_a_closed_access_window_gets_its_own_hint(session):
    session.write('ssh_down', 'Ventana de acceso cerrada para este usuario')
    session.b2('up')
    assert 'no RIGSA access window' in checks(session.status())['ssh_pc4']['hint']


def test_an_unknown_host_key_hint_says_to_ssh_once_by_hand(session):
    session.write('ssh_down', 'Host key verification failed.')
    up = session.b2('up')
    assert up.returncode == 1
    assert "run 'ssh tester@pc4.invalid' once by hand" in up.stderr
    assert 'setup_remote_b2' not in up.stderr


def test_a_guard_failure_is_a_red_check_and_the_radar_is_never_started(session):
    # Arrange: RIGSA's guard on pc4 refuses the radar
    msg = 'RIGSA in-person test (0 eth0): set RADAR_ALLOW_IN_TEST=1 only if RIGSA agreed'
    session.write('pc4/guard_fail', msg)
    # Act
    up = session.b2('up')
    time.sleep(2)               # the supervisor must not retry a guard refusal
    # Assert
    assert up.returncode == 1
    assert '[FAIL] RIGSA guard on pc4 (mirror)' in up.stdout
    assert pc4_starts(session) == []
    report = session.status()
    found = checks(report)
    assert found['pc4_guard']['ok'] is False and 'in-person' in found['pc4_guard']['value']
    assert 'RADAR_ALLOW_IN_TEST' in found['pc4_guard']['hint']
    assert found['radar_process']['ok'] is False
    assert report['parts']['radar']['state'] == 'failed'
    assert 'RADAR_ALLOW_IN_TEST' in report['parts']['radar']['last_error']
    assert report['parts']['radar']['restarts'] == 0
    assert report['parts']['link']['state'] == 'running'
    assert report['parts']['dash']['state'] == 'running'
    assert pc4_starts(session) == []


def test_the_real_pc4_script_reports_its_guard_over_the_managed_protocol(session):
    # Arrange: the real run_pc4_radar.sh on a pc4 whose entorno.sh selects the real channel
    write(str(session.repo / 'scripts' / 'run_pc4_radar.sh'), open(REAL_PC4).read(), 0o755)
    session.write('sdk/entorno.sh', 'export B2_DOMINIO=0 B2_INTERFAZ=eth0\n')
    # Act
    check = session.b2('check')
    # Assert
    assert check.returncode == 1
    found = checks(session.status())
    assert found['ssh_pc4']['ok'] is True
    assert found['pc4_guard']['ok'] is False
    assert 'RADAR_ALLOW_IN_TEST' in found['pc4_guard']['value']
    assert found['radar_process']['ok'] is False
    assert found['clock_offset_pc4']['ok'] is True


def test_the_real_pc4_script_with_the_mirror_selected_names_the_failed_checks(session):
    # Arrange: guard ok, but this pc4 has no Foxy, radar profile, serial ports ...
    write(str(session.repo / 'scripts' / 'run_pc4_radar.sh'), open(REAL_PC4).read(), 0o755)
    session.write('sdk/entorno.sh', 'export B2_DOMINIO=42 B2_INTERFAZ=lo\n')
    # Act
    up = session.b2('up', B2_BACKOFF_S='30')
    # Assert: the radar is reported with the reason, the session keeps running for the fix
    assert up.returncode == 1
    report = session.status()
    assert checks(report)['pc4_guard']['ok'] is True
    assert checks(report)['radar_process']['ok'] is False
    radar = report['parts']['radar']
    assert radar['state'] in ('reconnecting', 'failed')
    assert 'Foxy' in radar['last_error'] or 'XDS110' in radar['last_error']
    assert report['parts']['link']['state'] == 'running'


def test_the_pc4_clock_offset_is_reported_but_not_required(session):
    # Arrange: pc4's clock is 8 h ahead, as in the field
    session.write('pc4/skew', '28800')
    # Act
    up = session.b2('up')
    # Assert
    assert up.returncode == 0, up.stdout + up.stderr
    clock = checks(session.status())['clock_offset_pc4']
    assert clock['ok'] is False and abs(float(clock['value']) - 28800) <= 2
    assert 'restamped' in clock['hint']
    assert 'clock_offset_pc4' not in REQUIRED


def test_check_lists_every_red_item_with_a_one_line_hint_and_exits_nonzero(session):
    # Act: nothing running
    check = session.b2('check')
    # Assert
    assert check.returncode == 1
    report = session.status()
    red = [c for c in report['checks'] if c['ok'] is False]
    assert {'tunnel', 'bridge', 'radar_process'} <= {c['id'] for c in red}
    for c in red:
        assert c['hint'] and '\n' not in c['hint']
        assert c['hint'] in check.stdout


def test_unitree_env_is_red_when_the_messages_cannot_be_imported(session):
    # Arrange
    shutil.rmtree(session.home / 'remote' / 'unitree_ws' / 'py' / 'unitree_go')
    # Act
    check = session.b2('check')
    # Assert
    found = checks(session.status())['unitree_env']
    assert found['ok'] is False and 'import failed' in found['value']
    assert 'setup_remote_b2.sh' in found['hint']
    assert check.returncode == 1


def test_unitree_env_is_red_when_the_workspace_is_missing(session):
    os.unlink(session.home / 'remote' / 'unitree_ws' / 'install' / 'setup.bash')
    found = checks(session.status())['unitree_env']
    assert found['ok'] is False and 'missing' in found['value']


def test_the_supervisor_restarts_a_dead_link_with_backoff(session):
    # Arrange
    session.b2('up', B2_BACKOFF_S='1 2')
    before = (session.log / 'session' / 'link.pid').read_text().split()[0]
    # Act: the link dies
    subprocess.run(['kill', '-KILL', '--', f'-{before}'])
    # Assert: it is seen, then brought back with the restart counted
    seen = session.wait_for(lambda r: r['parts']['link']['state'] == 'reconnecting')
    assert seen['parts']['link']['last_error'] is None or seen['parts']['link']['last_error']
    done = session.wait_for(lambda r: r['parts']['link']['state'] == 'running'
                            and r['parts']['link']['restarts'] == 1)
    assert (session.log / 'session' / 'link.pid').read_text().split()[0] != before
    assert checks(done)['tunnel']['ok'] is True
    assert 'link: restarted' in (session.log / 'session_supervisor.log').read_text()


def test_the_supervisor_restarts_a_radar_that_died_on_pc4(session):
    # Arrange
    session.b2('up', B2_BACKOFF_S='1')
    first = radar_pid(session)
    os.kill(first, 9)
    # Act / Assert
    done = session.wait_for(lambda r: r['parts']['radar']['state'] == 'running'
                            and r['parts']['radar']['restarts'] == 1)
    assert radar_pid(session) != first
    assert checks(done)['radar_process']['ok'] is True


def managed_pc4_actions(run):
    return [cmd.rsplit(' ', 1)[-1] for _, cmd in ssh_actions(run)
            if cmd.endswith(('--managed-start', '--managed-stop'))]


def test_recover_returns_without_restarting_a_radar_or_link_that_runs(session):
    # Arrange: a healthy session; the supervisor decided on an older probe
    session.b2('up')
    first, actions = radar_pid(session), managed_pc4_actions(session)
    link_starts = (session.home / 'link_starts').read_text().split()
    # Act
    radar = session('--b2', '__recover', 'radar')
    link = session('--b2', '__recover', 'link')
    # Assert: "running again" (76), nothing stopped or started
    assert (radar.returncode, link.returncode) == (76, 76), radar.stderr + link.stderr
    assert radar_pid(session) == first and managed_pc4_actions(session) == actions
    assert (session.home / 'link_starts').read_text().split() == link_starts


def test_a_radar_that_is_back_when_recovery_starts_is_not_counted_as_a_restart(session):
    # Arrange: probes are rarer than the restart delay, so recovery starts on the stale probe
    session.b2('up', B2_BACKOFF_S='1', PC4_PROBE_S='4')
    first, actions = radar_pid(session), managed_pc4_actions(session)
    # Act: one probe lands in a restart's stop->start gap and sees the radar stopped
    session.write('pc4/lie_count', '1')
    log = session.log / 'session_supervisor.log'
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and 'nothing to restart' not in (
            log.read_text() if log.exists() else ''):
        time.sleep(0.2)
    # Assert
    assert 'radar: stopped' in log.read_text() and 'nothing to restart' in log.read_text()
    report = session.wait_for(lambda r: r['parts']['radar']['state'] == 'running')
    assert report['parts']['radar']['restarts'] == 0
    assert radar_pid(session) == first and managed_pc4_actions(session) == actions


def test_failed_restarts_back_off_and_do_not_storm(session):
    # Arrange: pc4 cannot start the radar
    session.write('pc4/start_fail', 'XDS110 serial ports: found 0 config + 0 data')
    up = session.b2('up', B2_BACKOFF_S='1 2 3')
    assert up.returncode == 1
    first_error = session.status()['parts']['radar']['last_error']
    # Act: watch the retries for a while
    time.sleep(9)
    # Assert: spaced by the growing delays, not every tick, and the reason is kept
    starts = pc4_starts(session)
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    assert 2 <= len(starts) <= 6, starts
    assert min(gaps) >= 0.9
    assert gaps[-1] >= 2.5 or len(gaps) < 3
    report = session.status()
    assert 'XDS110' in first_error and 'XDS110' in report['parts']['radar']['last_error']
    assert report['parts']['radar']['state'] == 'reconnecting'
    assert report['parts']['radar']['restarts'] >= 1
    # pc4 recovers: the radar comes back and the error stays on record
    os.unlink(session.home / 'pc4' / 'start_fail')
    done = session.wait_for(lambda r: r['parts']['radar']['state'] == 'running', seconds=30)
    assert 'XDS110' in done['parts']['radar']['last_error']


def test_down_wins_over_a_supervisor_that_is_backing_off(session):
    # Arrange: the link dies and cannot come back (window closed); retries are backing off
    session.b2('up', B2_BACKOFF_S='1 8')
    session.write('link_mode', 'no B2 access window is open right now')
    pid = (session.log / 'session' / 'link.pid').read_text().split()[0]
    subprocess.run(['kill', '-KILL', '--', f'-{pid}'])
    session.wait_for(lambda r: r['parts']['link']['state'] == 'reconnecting'
                     and 'access window' in (r['parts']['link']['last_error'] or ''), seconds=30)
    # Act
    down = session.b2('down')
    # A retry may legitimately land before `down` takes the lock; count from when it returns
    starts = len((session.home / 'link_starts').read_text().split())
    time.sleep(3)
    # Assert: stopped for good, nothing restarted, nothing left
    assert down.returncode == 0, down.stdout + down.stderr
    assert len((session.home / 'link_starts').read_text().split()) == starts
    assert ours(session.repo) == [] and ours(session.home) == []
    assert {p['state'] for p in session.status()['parts'].values()} == {'stopped'}


def test_logs_come_from_the_part_and_from_pc4(session):
    session.b2('up')
    assert 'radar driver up' in session.b2('logs', 'radar').stdout
    assert 'Running' in session.b2('logs', 'link').stdout
    assert 'Detector ready' in session.b2('logs', 'dash').stdout
    assert session.b2('logs', 'nonsense').returncode == 1


# ---- local.env: written by `scripts/b2 set`, read by every script

ENV_TEXT = '''# my settings
export B2_SSH=me@pc4   # keep
CLUTTER_REMOVAL=false
RECORD_RAW_STATE=1

# trailing comment
'''


def settings_module():
    spec = importlib.util.spec_from_file_location(
        'b2_settings', os.path.join(SCRIPTS, 'b2_settings.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_set_rewrites_only_the_setting_and_keeps_every_other_line(session):
    # Arrange
    path = session.repo / 'local.env'
    path.write_text(ENV_TEXT)
    # Act
    result = session.b2('set', 'CLUTTER_REMOVAL', 'auto', 'POSE_OFFSET_S', '-0.1')
    # Assert
    assert result.returncode == 0, result.stderr
    assert path.read_text() == ENV_TEXT.replace('CLUTTER_REMOVAL=false', 'CLUTTER_REMOVAL=auto') \
        + 'POSE_OFFSET_S=-0.1\n'
    settings = session.status()['settings']
    assert settings['CLUTTER_REMOVAL'] == 'auto' and settings['POSE_OFFSET_S'] == '-0.1'
    assert settings['B2_SSH'] == 'me@pc4'


def test_set_creates_the_file_and_replaces_the_winning_assignment(session):
    path = session.repo / 'local.env'
    assert session.b2('set', 'POSE_OFFSET_S', '0.05').returncode == 0
    assert path.read_text() == 'POSE_OFFSET_S=0.05\n'
    path.write_text('export POSE_OFFSET_S=1\nOTHER=1\nPOSE_OFFSET_S=2')
    assert session.b2('set', 'POSE_OFFSET_S', '-0.08').returncode == 0
    assert path.read_text() == 'export POSE_OFFSET_S=1\nOTHER=1\nPOSE_OFFSET_S=-0.08\n'


@pytest.mark.parametrize('args', [
    ('CLUTTER_REMOVAL', 'true'), ('CLUTTER_REMOVAL', 'maybe'), ('POSE_OFFSET_S', 'fast'),
    ('POSE_OFFSET_S', '9'), ('B2_SSH', 'x@y'), ('POSE_OFFSET_S',)])
def test_set_refuses_bad_values_and_leaves_the_file_alone(session, args):
    path = session.repo / 'local.env'
    path.write_text(ENV_TEXT)
    result = session.b2('set', *args)
    assert result.returncode != 0
    assert path.read_text() == ENV_TEXT


def test_set_writes_through_a_symlinked_local_env(session, tmp_path):
    target = tmp_path / 'shared' / 'local.env'
    target.parent.mkdir()
    target.write_text(ENV_TEXT)
    link = session.repo / 'local.env'
    link.symlink_to(target)
    assert session.b2('set', 'CLUTTER_REMOVAL', 'auto').returncode == 0
    assert link.is_symlink() and os.readlink(link) == str(target)
    assert target.read_text() == ENV_TEXT.replace('CLUTTER_REMOVAL=false', 'CLUTTER_REMOVAL=auto')


def test_set_waits_for_the_local_env_lock_the_panel_also_takes(session):
    path = session.repo / 'local.env'
    path.write_text(ENV_TEXT)
    with open(f'{path}.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        setter = subprocess.Popen(['python3', os.path.join(SCRIPTS, 'b2_settings.py'), str(path),
                                   'CLUTTER_REMOVAL', 'auto'])
        time.sleep(1)
        assert setter.poll() is None and path.read_text() == ENV_TEXT   # blocked, nothing written
    assert setter.wait(timeout=10) == 0
    assert 'CLUTTER_REMOVAL=auto' in path.read_text()


def test_settings_update_keeps_crlf_endings_of_the_replaced_line():
    update = settings_module().update
    updated = update('A=1\r\nPOSE_OFFSET_S=1\r\n', {'POSE_OFFSET_S': '0.5'})
    assert updated == 'A=1\r\nPOSE_OFFSET_S=0.5\r\n'
