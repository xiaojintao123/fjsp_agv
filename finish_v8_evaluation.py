"""Complete missing evaluations without changing frozen training code or checkpoints."""
from pathlib import Path
import hashlib, json, os, subprocess, sys, time
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/paper_state_fix_20261030'
SOURCE=STAGE/'source_v8'
FAMILIES=['nominal','transport','breakdown','rework']

def read(p): return json.loads(p.read_text(encoding='utf8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf8')
    for n in range(50):
        try:t.replace(p);return
        except PermissionError:
            if n==49:raise
            time.sleep(.02)
def verify():
    assert all(sha(SOURCE/k)==v for k,v in read(STAGE/'source_v8_hashes.json').items())
    assert all(sha(ROOT/k)==v for k,v in read(STAGE/'protected_v7_results.json').items())
def state(active,completed,status='running',**extra):
    atomic(STAGE/'pipeline_status.json',dict(status=status,method_version=8,seed=50,episodes_per_model=2000,
        completed=completed,pending=[f for f in FAMILIES if f not in completed and not any(w['family']==f for w in active)],
        workers=[dict(pid=w['p'].pid,family=w['family'],mode='evaluate') for w in active],
        recovery='Evaluation only; all 8000 training episodes already finished',**extra))
def main():
    verify()
    # Keep the previous failure evidence before writing the resumed live state.
    previous=STAGE/'pipeline_status_before_evaluation_recovery.json'
    if not previous.exists():atomic(previous,read(STAGE/'pipeline_status.json'))
    checkpoints={str(p.relative_to(STAGE)):sha(p) for f in FAMILIES
        for p in (STAGE/'results'/f/'seed_50').rglob('*') if p.is_file()}
    atomic(STAGE/'recovery_protected_training_hashes.json',checkpoints)
    completed=[f for f in FAMILIES if (STAGE/'results'/f/'results.json').exists()]
    active=[]
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        MAPPO_STRICT='1',FJSP_V8_OUT=str(STAGE/'results'))
    try:
        for f in FAMILIES:
            assert read(STAGE/'results'/f/'seed_50/progress.json')['status']=='complete'
            if f in completed:continue
            log=(STAGE/f'evaluate_{f}_recovery.log').open('a',encoding='utf8')
            p=subprocess.Popen([sys.executable,'-u',str(SOURCE/'paper_v8_experiment.py'),'evaluate','--family',f,'--seed','50'],
                cwd=SOURCE,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            active.append(dict(family=f,p=p,log=log))
        while active:
            state(active,completed)
            for w in active[:]:
                code=w['p'].poll()
                if code is None:continue
                w['log'].close();active.remove(w)
                atomic(STAGE/f'evaluate_{w["family"]}_recovery_exit.json',dict(exit_code=code,completed=code==0))
                if code:raise RuntimeError(f'{w["family"]} evaluation exited with {code}; see recovery log')
                verify();completed.append(w['family'])
            if active:time.sleep(3)
        assert all(sha(STAGE/k)==v for k,v in checkpoints.items())
        results={f:read(STAGE/'results'/f/'results.json') for f in FAMILIES}
        assert all(r['all_completed'] for r in results.values())
        atomic(STAGE/'completion.json',dict(status='complete',families=FAMILIES,episodes=8000,
            schedules=sum(len(r['cases'])*len(r['test_seeds'])*r['repetitions']*11 for r in results.values()),
            training_hashes_unchanged=True,source_hashes_unchanged=True))
        state([],completed,'complete')
    except Exception as exc:
        for w in active:
            if w['p'].poll() is None:w['p'].terminate()
            w['log'].close()
        state([],completed,'failed',error=str(exc));raise
if __name__=='__main__':main()
