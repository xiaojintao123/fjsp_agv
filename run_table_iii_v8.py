"""Freeze and run complete Table III coverage; two worker processes at most."""
from pathlib import Path
import hashlib,itertools,json,os,random,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/table_iii_v8_20261031'
OLD=ROOT/'experiments/paper_state_fix_20261030'
SOURCE=STAGE/'source_v8'
WORKER=ROOT/'table_iii_v8.py'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf8')
    for attempt in range(50):
        try:tmp.replace(p);return
        except PermissionError:
            if attempt==49:raise
            time.sleep(.02)
def freeze():
    if SOURCE.exists():raise RuntimeError('Existing experiment; refuse restart/overwrite')
    names=read(OLD/'source_v8_hashes.json');SOURCE.mkdir(parents=True)
    for name,h in names.items():
        assert sha(OLD/'source_v8'/name)==h
        target=SOURCE/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(OLD/'source_v8'/name,target)
    atomic(STAGE/'source_v8_hashes.json',names)
    protected={str(p.relative_to(ROOT)):sha(p) for p in (OLD/'results').rglob('*') if p.is_file()}
    fig6=ROOT/'experiments/fig6_reward_v8_20261031'
    for p in list((fig6/'results').rglob('*'))+[fig6/'results_fig6.json']:
        if p.is_file():protected[str(p.relative_to(ROOT))]=sha(p)
    atomic(STAGE/'protected_results_hashes.json',protected)
    files=('table_iii_v8.py','run_table_iii_v8.py')
    for name in files:
        p=STAGE/'orchestration_source'/name;p.parent.mkdir(exist_ok=True);shutil.copy2(ROOT/name,p)
    atomic(STAGE/'orchestration_hashes.json',{n:sha(ROOT/n) for n in files})
    rng=random.Random(20261101);grid=list(itertools.product((100,150,200),(1.5,2.),(.9,.95)))
    cases=[]
    for i in range(20):
        j,d,u=rng.choice(grid);cases.append(dict(instance=i+1,seed=84001+i,case=dict(jnew=j,DDTH=d,U=u)))
    atomic(STAGE/'test_instances.json',cases)
    atomic(STAGE/'protocol.json',dict(experiment='Table III and supplementary S-II',method_version=8,
        published_scope='10 MAPPO models, 20 random instances, four removed strategies; per-model mean/std of instance SP',
        reconstruction='Train ten full-method models with independent seeds, then remove one decoder strategy per evaluation',
        certainty='Published text does not fully disclose generation/training of the ten models or retraining of removed branches',
        seeds=list(range(50,60)),reused_seed50=str(OLD/'results/nominal/seed_50/best'),
        new_training_seeds=list(range(51,60)),episodes_per_model=2000,new_training_episodes=18000,
        reward_alpha=10,conditions=['X','Sigmoid','TS','MS','AS'],schedules=1000,
        same_checkpoint_for_all_conditions=True,separate_variant_retraining=False,
        validation='Same fixed 15 validation instances; every100 episodes; test not used for checkpoint selection',
        testing='20 paired local nominal instances; all five conditions share task pool and simulator',
        test_manifest_sha256=sha(STAGE/'test_instances.json'),test_generator_seed=20261101,
        test_distribution_certainty='Uniform random published nominal grid; author exact 20 instances unavailable',
        baseline_pool='Full anticipatory task pool, no ready-only filter added for ablations',
        score='SP=(TTC_removed-TTC_X)/TTC_X*100, per-model mean/std over20; keep all positive and negative values',
        inherited_interpretations=read(SOURCE/'paper_v8_definitions.json')['interpretations'],max_workers=2))
def verify():
    assert all(sha(SOURCE/n)==h for n,h in read(STAGE/'source_v8_hashes.json').items())
    assert all(sha(ROOT/n)==h for n,h in read(STAGE/'protected_results_hashes.json').items())
    assert all(sha(ROOT/n)==h for n,h in read(STAGE/'orchestration_hashes.json').items())
    assert sha(STAGE/'test_instances.json')==read(STAGE/'protocol.json')['test_manifest_sha256']
def launch(mode,seed=50):
    log=(STAGE/f'{mode}_{seed}.log').open('a',encoding='utf8')
    proc=subprocess.Popen([sys.executable,'-u',str(WORKER),mode,'--seed',str(seed)],cwd=ROOT,
        env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAPPO_STRICT='1'),
        stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return dict(p=proc,log=log,mode=mode,seed=seed)
def state(status,active=(),completed=(),**extra):
    atomic(STAGE/'pipeline_status.json',dict(status=status,experiment='TableIII',method_version=8,
        models=10,episodes_per_model=2000,new_training_episodes=18000,reused_seed=50,completed=list(completed),
        workers=[dict(pid=w['p'].pid,seed=w['seed'],mode=w['mode']) for w in active],**extra))
def main():
    freeze();active=[];completed=[]
    try:
        verify();active=[launch('preflight')]
        while active[0]['p'].poll() is None:state('preflight',active);time.sleep(3)
        w=active.pop();w['log'].close()
        if w['p'].returncode:raise RuntimeError(f'preflight exited {w["p"].returncode}; see log')
        assert read(STAGE/'preflight_validation.json')['status']=='passed'
        verify();atomic(STAGE/'training_gate.json',dict(status='passed',decoder_formula_tests=15,
            complete_preflight_schedules=5,frozen_simulator_unchanged=True,earlier_v8_training_validation_reused=True))
        pending=list(range(51,60));active=[launch('evaluate',50)]
        while pending or active:
            while pending and len(active)<2:active.append(launch('train',pending.pop(0)))
            remaining=[]
            for w in active:
                code=w['p'].poll()
                if code is None:remaining.append(w);continue
                w['log'].close();atomic(STAGE/f'{w["mode"]}_{w["seed"]}_exit.json',dict(exit_code=code))
                if code:raise RuntimeError(f'{w["mode"]} seed={w["seed"]} exited {code}; see log')
                verify()
                if w['mode']=='train':remaining.append(launch('evaluate',w['seed']))
                else:completed.append(w['seed'])
            active=remaining;state('running',active,completed,pending_training=pending)
            if active:time.sleep(3)
        active=[launch('summarize')]
        while active[0]['p'].poll() is None:state('summarizing',active,completed);time.sleep(2)
        w=active.pop();w['log'].close()
        if w['p'].returncode:raise RuntimeError(f'summarize exited {w["p"].returncode}')
        verify();assert read(STAGE/'table_iii_results.json')['complete_schedules']==1000
        state('complete',(),completed)
    except Exception as exc:
        for w in active:
            if w['p'].poll() is None:w['p'].terminate()
            w['log'].close()
        state('failed',(),completed,error=str(exc));raise
if __name__=='__main__':main()
