"""Freeze repaired implementation, then run bounded preflights and fixed validation."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/machine_decoder_fix_20261103'

def read(path):return json.loads(path.read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def atomic(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
    for attempt in range(60):
        try:os.replace(tmp,path);return
        except PermissionError:
            if attempt==59:raise
            time.sleep(.05)

def resume_status():
    # Recover the final receipts without re-running completed preflight training.
    from run_drl_comparison_v8 import process_info
    path=STAGE/'checks_queue.json';state=read(path)
    assert not any(j['status']=='queued' for j in state['jobs']), 'Unlaunched jobs need explicit recovery'
    while any(j['status']=='running' for j in state['jobs']):
        for job in state['jobs']:
            if job['status']!='running':continue
            mode,family,variant=job['mode'],job['family'],job['variant']
            receipt=(STAGE/f'recovery_{variant}.json' if mode=='recovery' else
                STAGE/f'smoke_{variant}_{family}.json' if mode=='smoke' else
                STAGE/'validation'/family/variant/'results.json')
            alive=process_info(job['pid'])['alive']
            if receipt.exists() and read(receipt)['status'] in ('passed','complete') and not alive:
                job.update(status='complete',recovered_from_receipt=True,ended=time.time())
            elif not alive:
                job['status']='failed'
        state['updated']=time.time();atomic(path,state);time.sleep(2)
    state['status']='complete' if all(j['status']=='complete' for j in state['jobs']) else 'failed'
    state['coordinator_recovery']='Windows transient file sharing violation; completed training was not repeated'
    atomic(path,state);print(state['status'],flush=True)

def main():
    assert read(STAGE/'unit_validation.json')['status']=='passed'
    assert not (STAGE/'checks_queue.json').exists(),'Inspect existing queue before reuse'
    original=read(ROOT/'experiments/paper_state_fix_20261030/source_v8_hashes.json')
    atomic(STAGE/'source_v9_hashes.json',{rel:sha(STAGE/'source_v9'/rel) for rel in original})
    files=['machine_fix_v9.py','train_machine_fix_v9.py','validate_machine_fix_v9.py']
    atomic(STAGE/'implementation_hashes.json',{rel:sha(ROOT/rel) for rel in files})
    snapshot=STAGE/'orchestration_source';snapshot.mkdir(exist_ok=True)
    for rel in files+['run_machine_fix_checks_v9.py']:(snapshot/rel).write_bytes((ROOT/rel).read_bytes())
    jobs=[]
    for variant,families in [('tie',('nominal','breakdown','rework','transport')),('tie_scale',('nominal','breakdown'))]:
        for family in families:jobs.append(dict(mode='smoke',family=family,variant=variant,status='queued'))
    for family in ('nominal','breakdown','rework','transport'):
        for variant in ('legacy','tie'):jobs.append(dict(mode='validation',family=family,variant=variant,status='queued'))
    for variant in ('tie','tie_scale'):jobs.append(dict(mode='recovery',family='nominal',variant=variant,status='queued'))
    state=dict(status='running',jobs=jobs,formal_training_started=False,
        formal_test_evaluation_started=False,validation_schedules=180,
        validation_seeds=list(range(61000,61005)),smoke_training_episodes=64,created=time.time())
    path=STAGE/'checks_queue.json';atomic(path,state);active=[]
    while any(j['status'] in ('queued','running') for j in jobs):
        while len(active)<4:
            ready=[]
            for j in jobs:
                if j['status']!='queued':continue
                if j['mode']=='recovery' and not (STAGE/f'smoke_{j["variant"]}_nominal.json').exists():continue
                if j['mode'] in ('smoke','recovery') and sum(x[0]['mode'] in ('smoke','recovery') for x in active)>=2:continue
                ready.append(j)
            if not ready:break
            job=ready[0];label=f'{job["mode"]}_{job["variant"]}_{job["family"]}'
            log=(STAGE/f'{label}.log').open('w',encoding='utf8')
            if job['mode']=='validation':args=['machine_fix_v9.py','validate','--family',job['family'],'--variant',job['variant']]
            else:args=['validate_machine_fix_v9.py',job['mode'],'--family',job['family'],'--variant',job['variant']]
            p=subprocess.Popen([sys.executable,'-u',*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
            job.update(status='running',pid=p.pid,started=time.time());active.append((job,p,log))
        for job,p,log in active[:]:
            code=p.poll()
            if code is None:continue
            log.close();active.remove((job,p,log));job.update(status='complete' if code==0 else 'failed',exit_code=code,ended=time.time())
            print(f'{job["mode"]} {job["variant"]} {job["family"]} {job["status"]}',flush=True)
        if not active and any(j['status']=='queued' for j in jobs):
            # Avoid spinning if an upstream required smoke failed.
            for j in jobs:
                if j['status']=='queued':j['status']='dependency_failed'
        state['updated']=time.time();atomic(path,state);time.sleep(2)
    state['status']='complete' if all(j['status']=='complete' for j in jobs) else 'failed';atomic(path,state)

if __name__=='__main__':
    if '--resume-status' in sys.argv:resume_status()
    else:main()
