"""Bounded preflight -> 128-episode screening -> optional fresh validation. No full retraining."""
from pathlib import Path
import argparse,ctypes,hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/reference_optimization_20261103'

def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
    for i in range(100):
        try:os.replace(tmp,path);return
        except PermissionError:
            if i==99:raise
            time.sleep(.03)

def run_jobs(jobs,stage,concurrency):
    state=dict(status='running',stage=stage,jobs=jobs,started=time.time(),formal_retraining_started=False)
    path=STAGE/f'queue_{stage}.json';assert not path.exists(),'Inspect prior queue before resuming'
    atomic(path,state);active=[]
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONIOENCODING='utf-8')
    while any(j['status'] in ('queued','running') for j in jobs):
        while len(active)<concurrency:
            ready=[]
            for job in jobs:
                if job['status']!='queued':continue
                if job.get('depends_on') and not (STAGE/job['depends_on']).exists():continue
                ready.append(job)
            if not ready:break
            job=ready[0];log=(STAGE/f'{stage}_{job["label"]}.log').open('w',encoding='utf8')
            process=subprocess.Popen([sys.executable,'-u',*job['args']],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            job.update(status='running',pid=process.pid,started=time.time());active.append((job,process,log))
        for job,process,log in active[:]:
            code=process.poll()
            if code is None:continue
            log.close();active.remove((job,process,log))
            job.update(status='complete' if code==0 else 'failed',exit_code=code,ended=time.time())
            print(f'{stage} {job["label"]} {job["status"]}',flush=True)
        if not active and any(j['status']=='queued' for j in jobs):
            for job in jobs:
                if job['status']=='queued':job['status']='dependency_failed'
        state['updated']=time.time();atomic(path,state);time.sleep(2)
    state['status']='complete' if all(j['status']=='complete' for j in jobs) else 'failed';atomic(path,state)
    if state['status']!='complete':raise RuntimeError(f'{stage} failed; logs retained')

def main(concurrency):
    assert read(STAGE/'unit_validation.json')['status']=='passed'
    original=read(ROOT/'experiments/machine_decoder_fix_20261103/source_v9_hashes.json')
    keys=list(original)+['LICENSE-MAPPO.txt','THIRD_PARTY_NOTICES.md']
    atomic(STAGE/'source_v10_hashes.json',{rel:sha(STAGE/'source_v10'/rel) for rel in keys})
    files=['reference_screen_v10.py','train_reference_screen_v10.py','validate_reference_screen_v10.py']
    atomic(STAGE/'implementation_hashes.json',{f:sha(ROOT/f) for f in files})
    snapshot=STAGE/'orchestration_source';snapshot.mkdir(exist_ok=True)
    for f in files+['run_reference_optimization_v10.py','analyze_reference_screen_v10.py','confirm_reference_screen_v10.py']:
        (snapshot/f).write_bytes((ROOT/f).read_bytes())
    profiles=list(read(STAGE/'screening_plan.json')['profiles']);preflight=[]
    for profile in profiles:
        preflight.append(dict(label=profile+'_nominal',status='queued',args=['validate_reference_screen_v10.py','smoke','--profile',profile]))
    preflight.append(dict(label='reference_explore_breakdown',status='queued',args=['validate_reference_screen_v10.py','smoke','--family','breakdown']))
    preflight.append(dict(label='recovery',status='queued',depends_on='smoke_reference_explore_nominal.json',
        args=['validate_reference_screen_v10.py','recovery']))
    run_jobs(preflight,'preflight',min(concurrency,3))
    assert read(STAGE/'recovery_validation.json')['status']=='passed'
    atomic(STAGE/'screen_preflight_gate.json',dict(status='passed',driver_hash=sha(ROOT/'train_reference_screen_v10.py'),
        plan_sha256=sha(STAGE/'screening_plan.json'),formal_retraining_allowed=False))
    plan=read(STAGE/'screening_plan.json');jobs=[]
    for family in plan['families']:
        for seed in plan['training_seeds']:
            for profile in profiles:
                jobs.append(dict(label=f'{profile}_{family}_{seed}',profile=profile,family=family,seed=seed,status='queued',
                    args=['train_reference_screen_v10.py','--family',family,'--variant',profile,'--seed',str(seed),'--limit',str(plan['episodes_per_model'])]))
    run_jobs(jobs,'pilot',concurrency)
    subprocess.run([sys.executable,'analyze_reference_screen_v10.py'],cwd=ROOT,env=dict(os.environ,PYTHONIOENCODING='utf-8'),check=True)
    selected=read(STAGE/'selection.json')
    if selected['screen_passed']:
        jobs=[]
        for family in plan['families']:
            for seed in plan['training_seeds']:
                for profile in ('baseline',selected['selected_profile']):
                    jobs.append(dict(label=f'{profile}_{family}_{seed}',status='queued',args=['confirm_reference_screen_v10.py',
                        '--family',family,'--profile',profile,'--seed',str(seed)]))
        run_jobs(jobs,'confirmation',concurrency)
    atomic(STAGE/'pipeline_status.json',dict(status='screen_complete',selected_profile=selected['selected_profile'],
        screen_passed=selected['screen_passed'],confirmation_ran=selected['screen_passed'],formal_retraining_started=False,
        reserved_final_test_evaluated=False,updated=time.time()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--concurrency',type=int,default=4);a=p.parse_args();assert 1<=a.concurrency<=4;main(a.concurrency)
