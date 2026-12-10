"""Freeze, test, check parameter updates, then fresh train four SF5-corrected models."""
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys, time, zipfile
ROOT = Path(__file__).resolve().parent
STAGE = ROOT/'experiments/paper_state_fix_20261030'
SOURCE = STAGE/'source_v8'
OLD = ROOT/'experiments/reference_alignment_20261029'
FAMILIES = ['nominal', 'transport', 'breakdown', 'rework']
ENV = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MAPPO_STRICT='1')


def read(path): return json.loads(path.read_text(encoding='utf8'))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    for attempt in range(50):
        try: tmp.replace(path); return
        except PermissionError:
            if attempt == 49: raise
            time.sleep(.02)


def verify():
    assert all(sha(SOURCE/k) == v for k,v in read(STAGE/'source_v8_hashes.json').items())
    assert all(sha(OLD/'source_v7'/k) == v for k,v in read(OLD/'source_v7_hashes.json').items())
    assert all(sha(ROOT/k) == v for k,v in read(STAGE/'protected_v7_results.json').items())


def freeze():
    if SOURCE.exists(): raise RuntimeError('Existing v8 snapshot: refuse restart/overwrite')
    names = list(read(OLD/'source_v7_hashes.json')) + ['paper_v8_protocol.py', 'paper_v8_experiment.py',
        'validate_preflight_v8.py', 'tests/test_paper_v8.py', 'paper_v8_definitions.json']
    SOURCE.mkdir(parents=True)
    manifest = {}
    for name in names:
        dst = SOURCE/name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, dst)
        manifest[name] = sha(dst)
    atomic(STAGE/'source_v8_hashes.json', manifest)
    with zipfile.ZipFile(STAGE/'source_v8.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for name in names: z.write(SOURCE/name, name)
    protected = {str(p.relative_to(ROOT)):sha(p) for p in (OLD/'results').rglob('*') if p.is_file()}
    atomic(STAGE/'protected_v7_results.json', protected)
    verify()


def launch(family, mode, preflight=False):
    label = ('preflight' if preflight else mode)+'_'+family
    log = (STAGE/f'{label}.log').open('a', encoding='utf8')
    args = [sys.executable, '-u', str(SOURCE/'paper_v8_experiment.py'), mode, '--family', family,
            '--seed', '48' if preflight else '50']
    if mode == 'train': args += ['--episodes', '8' if preflight else '2000', '--validation-every', '8' if preflight else '100']
    env = dict(ENV, FJSP_V8_OUT=str(STAGE/('preflight' if preflight else 'results')))
    process = subprocess.Popen(args, cwd=SOURCE, env=env, stdout=log, stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return dict(p=process, log=log, family=family, mode=mode, label=label)


def state(status, active=(), completed=(), **extra):
    atomic(STAGE/'pipeline_status.json', dict(status=status, method_version=8, seed=50, episodes_per_model=2000,
        completed=list(completed), pending=[f for f in FAMILIES if f not in completed and not any(w['family']==f for w in active)],
        workers=[dict(pid=w['p'].pid, family=w['family'], mode=w['mode']) for w in active], **extra))


def command(script, args=(), label='validation'):
    with (STAGE/f'{label}.log').open('w', encoding='utf8') as log:
        subprocess.run([sys.executable, *script, *args], cwd=SOURCE,
            env=dict(ENV, FJSP_V8_OUT=str(STAGE/'results')), stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    freeze()
    active=[]
    try:
        state('preflight')
        command(['-m', 'unittest', 'discover', '-s', 'tests', '-v'], label='unit_tests')
        atomic(STAGE/'unit_tests_validation.json', dict(status='passed', tests=38))
        for family in FAMILIES:
            active=[launch(family, 'train', preflight=True)]
            while active[0]['p'].poll() is None:
                state('preflight', preflight_family=family); time.sleep(2)
            worker=active.pop(); worker['log'].close()
            if worker['p'].returncode: raise RuntimeError(f'{worker["label"]} failed; see log')
        command([str(SOURCE/'validate_preflight_v8.py')], ['--stage', str(STAGE)], 'preflight_validation_run')
        assert read(STAGE/'preflight_validation.json')['status']=='passed'
        verify()
        atomic(STAGE/'training_gate.json', dict(status='passed', source='Paper Table II SF5 mean/std CTM',
            fresh_start=True, score_proximity_used=False, preflight_episodes=32))
        pending=list(FAMILIES); completed=[]
        while pending or active:
            while pending and len(active)<2: active.append(launch(pending.pop(0), 'train'))
            remaining=[]
            for worker in active:
                code=worker['p'].poll()
                if code is None: remaining.append(worker); continue
                worker['log'].close()
                if code: raise RuntimeError(f'{worker["label"]} failed; see log')
                verify()
                if worker['mode']=='train': remaining.append(launch(worker['family'], 'evaluate'))
                else: completed.append(worker['family'])
            active=remaining
            state('running', active, completed)
            if active: time.sleep(3)
        verify()
        results={f:read(STAGE/'results'/f/'results.json') for f in FAMILIES}
        assert all(r['all_completed'] for r in results.values())
        atomic(STAGE/'completion.json', dict(status='complete', families=FAMILIES, episodes=8000,
            schedules=sum(len(r['cases'])*len(r['test_seeds'])*r['repetitions']*11 for r in results.values())))
        state('complete', (), completed)
    except Exception as exc:
        for worker in active:
            if worker['p'].poll() is None: worker['p'].terminate()
            worker['log'].close()
        state('failed', error=str(exc))
        raise


if __name__=='__main__': main()
