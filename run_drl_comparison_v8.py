"""Detached bounded queue: four algorithms x four families, then paired tests."""
from pathlib import Path
import argparse,ctypes,hashlib,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parent;STAGE=ROOT/'experiments/v8_followup_20261102'
FAMILIES=('nominal','breakdown','rework','transport');METHODS=('Luo','Park','Li','Lei')
STATUS=STAGE/'comparison_pipeline.json'

def read(p):
    try:return json.loads(Path(p).read_text(encoding='utf8'))
    except (OSError,ValueError):return {}
def atomic(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
    for attempt in range(50):
        try:os.replace(tmp,p);return
        except PermissionError:
            if attempt==49:raise
            time.sleep(.02)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def process_info(pid):
    k=ctypes.windll.kernel32;k.OpenProcess.restype=ctypes.c_void_p
    handle=k.OpenProcess(0x1000,False,int(pid))
    if not handle:return dict(alive=False)
    try:
        code=ctypes.c_ulong();k.GetExitCodeProcess(ctypes.c_void_p(handle),ctypes.byref(code))
        values=[ctypes.c_ulonglong() for _ in range(4)]
        k.GetProcessTimes(ctypes.c_void_p(handle),*[ctypes.byref(x) for x in values])
        return dict(alive=code.value==259,exit_code=code.value,creation=values[0].value)
    finally:k.CloseHandle(ctypes.c_void_p(handle))

def verify():
    manifest=read(STAGE/'comparison_manifest.json');assert manifest['user_selected_local_definitions']
    for rel,value in manifest['files'].items():assert sha(ROOT/rel)==value,rel
    for rel,value in read(STAGE.parent/'paper_state_fix_20261030/source_v8_hashes.json').items():
        assert sha(STAGE.parent/'paper_state_fix_20261030/source_v8'/rel)==value,rel
    for method in METHODS:
        key=method.lower();pf=read(STAGE/f'{key}_preflight.json');rv=read(STAGE/f'{key}_recovery_validation.json')
        assert pf['status']==rv['status']=='passed'
        if method in ('Park','Li'):assert pf['source_hash']==rv['source_hash']==sha(ROOT/'v8_offpolicy_comparators.py')
        else:assert pf['adapter_hash']==sha(ROOT/f'v8_{key}_adapter.py')
        if method=='Lei':assert rv['adapter_hash']==sha(ROOT/'v8_lei_adapter.py') and rv['driver_hash']==sha(ROOT/'v8_lei_train.py')
        if method=='Luo':assert read(STAGE/'luo_family_smoke.json')['status']=='passed'
        ev=read(STAGE/'evaluation_preflight'/method/'results.json')
        assert ev['status']=='complete' and ev['independent_ttc_checked'] and ev['paired_instance_fingerprints_checked'] and ev['evaluation_normalizers_frozen']

def model_folder(method,family):return STAGE/'comparison'/method/family/'seed_50'
def completed(job,phase):
    method,family=job['method'],job['family']
    if phase=='train':
        r=read(model_folder(method,family)/'progress.json')
        return r.get('status')=='complete' and r.get('episode')==2000
    r=read(STAGE/'comparison_evaluation'/method/family/'results.json')
    expected=150 if family=='transport' else 60
    return r.get('status')=='complete' and r.get('complete_schedules')==expected and not r.get('preflight',True)

def command(job,phase):
    method,family=job['method'],job['family']
    if phase=='evaluate':return [sys.executable,'-u',str(ROOT/'evaluate_drl_comparison_v8.py'),'--method',method,'--family',family]
    script=f'v8_{method.lower()}_train.py' if method in ('Luo','Lei') else 'v8_offpolicy_comparators.py'
    args=[sys.executable,'-u',str(ROOT/script)]
    if method in ('Park','Li'):args+=['train','--method',method]
    return args+['--family',family,'--seed','50','--episodes','2000']

def run(concurrency):
    previous=read(STATUS);old_pid=previous.get('coordinator_pid')
    if old_pid and old_pid!=os.getpid() and process_info(old_pid)['alive']:raise RuntimeError('Existing coordinator is alive')
    verify();jobs=[]
    for family in FAMILIES:
        for method in METHODS:
            old=next((x for x in previous.get('jobs',[]) if x['family']==family and x['method']==method),{})
            job=dict(method=method,family=family,phase='queued',failures=old.get('failures',0))
            if completed(job,'train'):job['phase']='evaluate_pending'
            if completed(job,'evaluate'):job['phase']='complete'
            jobs.append(job)
    active={};children={}
    for item in previous.get('workers',[]):
        info=process_info(item['pid'])
        if info['alive'] and info.get('creation')==item.get('creation'):
            key=(item['method'],item['family']);active[key]=item
            next(j for j in jobs if (j['method'],j['family'])==key)['phase']=item['phase']
    started=time.time()
    def save():
        state=('running_with_errors' if any(j['phase']=='failed' for j in jobs) else 'running')
        if all(j['phase']=='complete' for j in jobs):state='complete'
        elif not active and not any(j['phase'] in ('queued','evaluate_pending') for j in jobs):state='failed'
        episodes=sum(read(model_folder(j['method'],j['family'])/'progress.json').get('episode',0) for j in jobs)
        schedules=sum(read(STAGE/'comparison_evaluation'/j['method']/j['family']/'progress.json').get('completed',0) for j in jobs)
        snapshot=dict(status=state,coordinator_pid=os.getpid(),concurrency=concurrency,
            started=previous.get('started',started),updated=time.time(),jobs=jobs,workers=list(active.values()),
            training_episodes=episodes,total_training_episodes=32000,completed_test_schedules=schedules,total_test_schedules=1320,
            local_definitions=True,models_per_method_family=1,episodes_per_model=2000)
        atomic(STATUS,snapshot)
        aggregate=read(STAGE/'pipeline_status.json')
        aggregate.update(phase='comparison_complete' if state=='complete' else 'comparison_training' if state.startswith('running') else 'comparison_attention',
            waiting_for=None,user_selected_local_definitions=True,comparison_status_source='comparison_pipeline.json',
            comparison=dict(status=state,training_episodes=episodes,total_training_episodes=32000,completed_test_schedules=schedules,total_test_schedules=1320),
            drl={m:'implementation_and_preflight_passed_in_formal_queue' for m in METHODS})
        atomic(STAGE/'pipeline_status.json',aggregate)
    save()
    while True:
        for key,item in list(active.items()):
            job=next(j for j in jobs if (j['method'],j['family'])==key)
            proc=children.get(key);info=process_info(item['pid'])
            alive=(proc.poll() is None) if proc is not None else info['alive'] and info.get('creation')==item.get('creation')
            if alive:continue
            phase=item['phase'];active.pop(key);children.pop(key,None)
            if completed(job,phase):
                job['phase']='evaluate_pending' if phase=='train' else 'complete'
                print(f'{key} {phase} completed',flush=True)
                if phase=='evaluate':subprocess.run([sys.executable,str(ROOT/'report_drl_comparison_v8.py')],cwd=ROOT,check=True)
            else:
                job['failures']+=1
                job['last_error']=dict(phase=phase,log=item['log'],exit_code=proc.returncode if proc else info.get('exit_code'))
                job['phase']=('queued' if phase=='train' else 'evaluate_pending') if job['failures']<=1 else 'failed'
                print(f'{key} failed, retry count={job["failures"]}',flush=True)
        for job in sorted(jobs,key=lambda j:j['phase']!='evaluate_pending'):
            if len(active)>=concurrency:break
            if job['phase'] not in ('queued','evaluate_pending'):continue
            verify();phase='train' if job['phase']=='queued' else 'evaluate'
            path=STAGE/'comparison_logs'/f'{job["method"]}_{job["family"]}_{phase}.log';path.parent.mkdir(exist_ok=True)
            with path.open('a',encoding='utf8') as stream:
                stream.write(f'\nCoordinator launch {time.time()} {phase}\n');stream.flush()
                proc=subprocess.Popen(command(job,phase),cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            key=(job['method'],job['family']);children[key]=proc
            active[key]=dict(method=job['method'],family=job['family'],phase=phase,pid=proc.pid,
                creation=process_info(proc.pid).get('creation'),log=str(path),command=command(job,phase))
            job['phase']=phase;save()
            print(f'started {key} {phase} pid={proc.pid}',flush=True)
        save()
        if not active and not any(j['phase'] in ('queued','evaluate_pending') for j in jobs):break
        time.sleep(5)
    subprocess.run([sys.executable,str(ROOT/'report_drl_comparison_v8.py')],cwd=ROOT,check=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--concurrency',type=int,default=3);a=p.parse_args();assert 1<=a.concurrency<=4;run(a.concurrency)
