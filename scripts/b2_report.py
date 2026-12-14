"""Render the single B2 status snapshot for the CLI and the dashboard."""

import json
import sys
import time


def main(mode, required):
    report = dict(time=int(time.time()), managed=False, parts={}, checks=[], settings={})
    items = iter(sys.stdin.buffer.read().decode('utf-8', 'replace').split('\0')[:-1])
    for kind in items:
        if kind == 'managed':
            report['managed'] = next(items) == 'true'
        elif kind == 'part':
            name, state, since, restarts, last_error = (next(items) for _ in range(5))
            report['parts'][name] = dict(state=state, since=int(since) if since else None,
                                         restarts=int(restarts), last_error=last_error or None)
        elif kind == 'check':
            name, label, ok, value, hint = (next(items) for _ in range(5))
            report['checks'].append(dict(id=name, label=label, ok=json.loads(ok),
                                         value=value, hint=hint))
        elif kind == 'setting':
            name, value = next(items), next(items)
            report['settings'][name] = value

    if mode == 'json':
        print(json.dumps(report, ensure_ascii=True))
        return 0
    if mode == 'status':
        for name, part in report['parts'].items():
            print(f'{name:10} {part["state"]} (restarts: {part["restarts"]})')
            if part['last_error']:
                print(f'  {part["last_error"]}')
    colors = {True: '\033[32m', False: '\033[31m', None: '\033[33m'}
    names = {True: 'OK', False: 'FAIL', None: 'N/A'}
    for check in report['checks']:
        ok = check['ok']
        name = f'{names[ok]:4}'
        if sys.stdout.isatty():
            name = f'{colors[ok]}{name}\033[0m'
        detail = f" — {check['hint']}" if ok is not True else ''
        value = ' '.join(check['value'].split())
        print(f"[{name}] {check['label']}: {value}{detail}")
    return int(mode == 'check' and any(
        check['id'] in required and check['ok'] is not True for check in report['checks']))


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2:]))
