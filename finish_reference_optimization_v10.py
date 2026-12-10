"""Finish auditing an existing screen; never launch or change training jobs."""
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / 'experiments/reference_optimization_20261103'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def atomic(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')
    for attempt in range(100):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 99:
                raise
            time.sleep(.03)


def alive(pid):
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x100000, False, pid)
    if not handle:
        return False
    try:
        return kernel.WaitForSingleObject(ctypes.c_void_p(handle), 0) == 258
    finally:
        kernel.CloseHandle(handle)


def finish(coordinator_pid, once=False):
    target = STAGE / 'completion_audit_status.json'
    report_script = ROOT / 'report_reference_optimization_v10.py'
    report_sha = hashlib.sha256(report_script.read_bytes()).hexdigest()
    while True:
        state_path = STAGE / 'pipeline_status.json'
        state = read(state_path) if state_path.exists() else None
        failed = [name for name in ('preflight', 'pilot', 'confirmation')
                  if (STAGE / f'queue_{name}.json').exists()
                  and read(STAGE / f'queue_{name}.json')['status'] == 'failed']
        if failed:
            atomic(target, dict(status='failed', failed_queues=failed,
                formal_retraining_started=False, updated=time.time()))
            return 1
        if state and state.get('status') == 'screen_complete':
            assert hashlib.sha256(report_script.read_bytes()).hexdigest() == report_sha
            env = dict(os.environ, PYTHONIOENCODING='utf-8')
            with (STAGE / 'completion_audit.log').open('w', encoding='utf8') as log:
                result = subprocess.run([sys.executable, str(report_script)], cwd=ROOT,
                    env=env, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            atomic(target, dict(status='complete' if result.returncode == 0 else 'failed',
                exit_code=result.returncode, report_script_sha256=report_sha,
                report=str(ROOT.parent / 'output/GitHub参考优化筛选结果-v10-2026-11-03.md'),
                formal_retraining_started=False, updated=time.time()))
            return result.returncode
        if not alive(coordinator_pid):
            # Allow the coordinator's final atomic write to become visible.
            time.sleep(2)
            if state_path.exists() and read(state_path).get('status') == 'screen_complete':
                continue
            atomic(target, dict(status='coordinator_stopped',
                coordinator_pid=coordinator_pid, formal_retraining_started=False,
                updated=time.time()))
            return 1
        if once:
            print(json.dumps(dict(status='waiting', coordinator_pid=coordinator_pid)))
            return 0
        time.sleep(5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--coordinator-pid', required=True, type=int)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    raise SystemExit(finish(args.coordinator_pid, args.once))
