"""Bounded inference-only queue; the already-running fault intervention is external."""
from pathlib import Path
import json, os, subprocess, sys, time
ROOT = Path(__file__).resolve().parent
OUT = ROOT/'experiments/lei_mechanism_audit_20261103'

def atomic(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')
    os.replace(tmp, path)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    # Fixed common mechanism grid: first two existing seeds in every case;
    # retain all five original fuzzy-transport repetitions. 78 schedules/arm.
    # The fault immediate arm additionally covers all ten seeds (60 schedules),
    # already launched separately before this queue.
    for family in ('nominal', 'breakdown', 'rework', 'transport'):
        for variant in ('full', 'rule_hold', 'rule_immediate', 'main_scta'):
            jobs.append(dict(family=family, variant=variant, status='queued'))
        if family != 'breakdown':
            jobs.append(dict(family=family, variant='immediate', status='queued'))
    # Start primary immediate controls and transport cases first to balance work.
    jobs.sort(key=lambda j: (j['variant'] != 'immediate', j['family'] != 'transport'))
    manifest = dict(scope='paired fixed-checkpoint diagnosis, not retrained ablations',
        common_grid='all cases, first two existing seeds, every original transport repeat',
        common_grid_schedules=78, formal_diagnostic_schedules=438,
        no_added_training=True, concurrency=5,
        external_job=dict(family='breakdown', variant='immediate', schedules=60), jobs=jobs)
    path = OUT/'queue.json'
    assert not path.exists(), 'Existing queue must be inspected before restart'
    atomic(path, manifest)
    active = []
    while any(j['status'] in ('queued', 'running') for j in jobs):
        while len(active) < 5 and any(j['status'] == 'queued' for j in jobs):
            job = next(j for j in jobs if j['status'] == 'queued')
            log = (OUT/f'{job["family"]}_{job["variant"]}.log').open('w', encoding='utf8')
            args = [sys.executable, '-u', str(ROOT/'diagnose_lei_contributions_v8.py'),
                '--family', job['family'], '--variant', job['variant'], '--control-grid']
            process = subprocess.Popen(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            job.update(status='running', pid=process.pid, started=time.time())
            active.append((job, process, log))
        for job, process, log in active[:]:
            code = process.poll()
            if code is None:
                continue
            log.close()
            job.update(status='complete' if code == 0 else 'failed', exit_code=code, ended=time.time())
            active.remove((job, process, log))
            print(f'{job["family"]} {job["variant"]} {job["status"]}', flush=True)
        manifest['updated'] = time.time()
        atomic(path, manifest)
        time.sleep(2)
    manifest['status'] = 'complete' if all(j['status']=='complete' for j in jobs) else 'failed'
    atomic(path, manifest)

if __name__ == '__main__':
    main()
