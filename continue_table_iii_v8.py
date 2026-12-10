"""Resume Table III after process loss, preserving interrupted legacy runs explicitly."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
import run_table_iii_v8 as base
ROOT=base.ROOT
STAGE=base.STAGE
DRIVER=ROOT/'table_iii_recoverable_train.py'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,d):base.atomic(p,d)
def state(status,active=(),completed=(),**extra):
    atomic(STAGE/'pipeline_status.json',dict(status=status,experiment='TableIII',method_version=8,models=10,
        episodes_per_model=2000,new_training_episodes=18000,reused_seed=50,completed=list(completed),
        workers=[dict(pid=w['p'].pid,seed=w['seed'],mode=w['mode']) for w in active],
        recovery='Complete runtime snapshots every10 episodes; interrupted legacy seed51/52 preserved and restarted',**extra))
def launch(mode,seed):
    log=(STAGE/f'recovery_{mode}_{seed}.log').open('a',encoding='utf8')
    args=([sys.executable,'-u',str(DRIVER),'--seed',str(seed)] if mode=='train' else
          [sys.executable,'-u',str(ROOT/'table_iii_v8.py'),mode,'--seed',str(seed)])
    proc=subprocess.Popen(args,cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',MAPPO_STRICT='1'),stdout=log,stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return dict(p=proc,seed=seed,mode=mode,log=log)
def archive_legacy():
    records=[];root=STAGE.resolve()
    for seed in range(51,60):
        folder=STAGE/f'results/nominal/seed_{seed}'
        if not folder.exists():continue
        progress=read(folder/'progress.json') if (folder/'progress.json').exists() else {}
        if progress.get('status')=='complete' or (folder/'runtime_latest.pth').exists() or (folder/'runtime_previous.pth').exists():continue
        target=STAGE/f'interrupted_runs/20261031_before_complete_snapshots/seed_{seed}'
        assert folder.resolve().is_relative_to(root) and target.resolve().is_relative_to(root)
        assert not target.exists(),'Legacy archive already exists; refuse duplicate restart'
        manifest={str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file()}
        target.parent.mkdir(parents=True,exist_ok=True)
        for attempt in range(30):
            try:folder.rename(target);break
            except PermissionError:
                if attempt==29:raise
                time.sleep(.1)
        assert all(sha(target/name)==h for name,h in manifest.items())
        records.append(dict(seed=seed,episodes=progress.get('episode'),archive=str(target),sha256=manifest))
    if records:atomic(STAGE/'interrupted_runs_manifest.json',dict(reason='No complete runtime state in legacy checkpoints',runs=records))
def verify_restarted_prefixes():
    path=STAGE/'interrupted_runs_manifest.json'
    if not path.exists():return
    target=STAGE/'restarted_prefix_validation.json'
    checked=read(target) if target.exists() else {}
    for run in read(path)['runs']:
        seed=run['seed'];key=str(seed)
        current=STAGE/f'results/nominal/seed_{seed}/history.jsonl'
        if key in checked or not current.exists():continue
        fresh=[]
        for line in current.read_text().splitlines():
            try:fresh.append(json.loads(line))
            except ValueError:break
        if len(fresh)<10:continue
        old=[json.loads(l) for l in (Path(run['archive'])/'history.jsonl').read_text().splitlines()]
        for a,b in zip(old[:10],fresh[:10]):
            assert {k:v for k,v in a.items() if k!='seconds'}=={k:v for k,v in b.items() if k!='seconds'},f'seed{seed} restart trajectory differs'
        checked[key]=dict(status='passed',episodes=10,identical_ignoring_wall_time=True)
    atomic(target,checked)
def main():
    base.verify()
    validation=STAGE/'recovery_equivalence_validation.json'
    while not validation.exists():
        from training_dashboard import process_alive
        validators=[w for w in read(STAGE/'pipeline_status.json').get('workers',[]) if w.get('mode')=='validate']
        if not validators or all(process_alive(w['pid']) is False for w in validators):
            raise RuntimeError('Recovery validation did not finish; inspect recovery_equivalence_error.log')
        time.sleep(3)
    assert read(STAGE/'recovery_equivalence_validation.json')['status']=='passed'
    previous=STAGE/'pipeline_status_before_process_recovery.json'
    if not previous.exists():atomic(previous,read(STAGE/'pipeline_status.json'))
    archive_legacy()
    files=('table_iii_recoverable_train.py','continue_table_iii_v8.py','validate_table_iii_recovery.py')
    manifest={name:sha(ROOT/name) for name in files}
    saved=STAGE/'recovery_driver_hashes.json'
    if saved.exists():assert read(saved)==manifest
    else:
        atomic(saved,manifest)
        for name in files:
            target=STAGE/'recovery_source'/name;target.parent.mkdir(exist_ok=True);target.write_bytes((ROOT/name).read_bytes())
    def verify():
        base.verify();assert all(sha(ROOT/name)==h for name,h in manifest.items())
    completed=[s for s in range(50,60) if (STAGE/f'evaluation/seed_{s}.json').exists()]
    pending=[]
    for seed in range(50,60):
        if seed in completed:continue
        folder=STAGE/f'results/nominal/seed_{seed}'
        progress=read(folder/'progress.json') if (folder/'progress.json').exists() else {}
        pending.append(('evaluate' if seed==50 or progress.get('status')=='complete' else 'train',seed))
    active=[]
    try:
        verify()
        while pending or active:
            while pending and len(active)<2:
                mode,seed=pending.pop(0);active.append(launch(mode,seed))
            finished=[];new=[]
            for w in active:
                code=w['p'].poll()
                if code is None:continue
                w['log'].close();atomic(STAGE/f'recovery_{w["mode"]}_{w["seed"]}_exit.json',dict(exit_code=code))
                if code:raise RuntimeError(f'{w["mode"]} seed{w["seed"]} exited {code}; full-state checkpoint retained')
                verify();finished.append(w)
                if w['mode']=='train':new.append(('evaluate',w['seed']))
                else:completed.append(w['seed'])
            active=[w for w in active if w not in finished]
            pending=new+pending
            verify_restarted_prefixes()
            state('running',active,completed,pending_jobs=[dict(mode=m,seed=s) for m,s in pending])
            if active:time.sleep(3)
        active=[launch('summarize',50)]
        while active[0]['p'].poll() is None:state('summarizing',active,completed);time.sleep(2)
        w=active.pop();w['log'].close()
        if w['p'].returncode:raise RuntimeError('Summary failed')
        verify();assert read(STAGE/'table_iii_results.json')['complete_schedules']==1000
        state('complete',(),completed)
    except Exception as err:
        for w in active:
            if w['p'].poll() is None:w['p'].terminate()
            w['log'].close()
        state('failed',(),completed,error=str(err));raise
if __name__=='__main__':main()
