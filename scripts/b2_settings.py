"""Write real-B2 settings into <repo>/local.env without touching any other line.

usage: b2_settings.py LOCAL_ENV KEY VALUE [KEY VALUE ...]

local.env is a sourced bash file shared by the scripts. A key that is already assigned has its last
assignment (the one that wins) replaced in place, keeping any `export` prefix; otherwise
`KEY=VALUE` is appended. Comments, blank lines and unrelated settings stay as they are.
A symlinked local.env is followed, and the read-modify-write runs under an exclusive flock on
`local.env.lock` next to the real file (the operator panel takes the same lock).
"""
import fcntl
import math
import os
import re
import sys
import tempfile

VALID = {
    'CLUTTER_REMOVAL': lambda v: v in ('false', 'auto'),
    'POSE_OFFSET_S': lambda v: re.fullmatch(r'[-+]?(\d+\.?\d*|\.\d+)', v) is not None
    and math.isfinite(float(v)) and abs(float(v)) <= 5.0,
}
EXPECTED = {
    'CLUTTER_REMOVAL': 'false or auto',
    'POSE_OFFSET_S': 'a number of seconds between -5 and 5',
}


def update(text, settings):
    """Return text with each KEY=VALUE of settings assigned."""
    lines = text.splitlines(keepends=True)
    for key, value in settings.items():
        pattern = re.compile(rf'^(\s*(?:export\s+)?){key}=')
        found = [i for i, line in enumerate(lines) if pattern.match(line)]
        if found:
            line = lines[found[-1]]
            ending = line[len(line.rstrip('\r\n')):]
            lines[found[-1]] = f'{pattern.match(line).group(1)}{key}={value}{ending or chr(10)}'
        else:
            if lines and not lines[-1].endswith('\n'):
                lines[-1] += '\n'
            lines.append(f'{key}={value}\n')
    return ''.join(lines)


def main(argv):
    if len(argv) < 4 or len(argv) % 2:
        print(__doc__, file=sys.stderr)
        return 2
    path = argv[1]
    settings = dict(zip(argv[2::2], argv[3::2]))
    for key, value in settings.items():
        if key not in VALID:
            print(f'ERROR: {key} is not a setting scripts/b2 writes (use {", ".join(VALID)})',
                  file=sys.stderr)
            return 2
        if not VALID[key](value):
            print(f'ERROR: {key} must be {EXPECTED[key]}, not {value!r}', file=sys.stderr)
            return 2
    path = os.path.realpath(path)
    with open(path + '.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            with open(path, encoding='utf-8', newline='') as f:
                text = f.read()
            mode = os.stat(path).st_mode & 0o777
        except FileNotFoundError:
            text, mode = '', 0o644
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix='.local.env.')
        try:
            with os.fdopen(fd, 'w', encoding='utf-8', newline='') as f:
                f.write(update(text, settings))
            os.chmod(tmp, mode)
            os.replace(tmp, path)
        except BaseException:
            os.unlink(tmp)
            raise
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
