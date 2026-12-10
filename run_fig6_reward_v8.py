"""Frozen Fig.6 protocol: preflight -> alpha0 fresh training -> 30 paired tests -> figures."""
from pathlib import Path
import hashlib,itertools,json,os,random,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/fig6_reward_v8_20261031'
OLD=ROOT/'experiments/paper_state_fix_20261030'
FROZEN=STAGE/'source_v8'
WORKER=ROOT/'fig6_reward_v8.py'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf8')
    for n in range(50):
        try:t.replace(p);return
        except PermissionError:
            if n==49:raise
            time.sleep(.02)
def freeze():
    if FROZEN.exists():raise RuntimeError('Existing experiment; refuse overwrite')
    manifest=read(OLD/'source_v8_hashes.json')
    assert all(sha(OLD/'source_v8'/n)==h for n,h in manifest.items())
    FROZEN.mkdir(parents=True)
    for name in manifest:
        dest=FROZEN/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(OLD/'source_v8'/name,dest)
    atomic(STAGE/'source_v8_hashes.json',manifest)
    protected={str(p.relative_to(ROOT)):sha(p) for p in (OLD/'results').rglob('*') if p.is_file()}
    atomic(STAGE/'protected_v8_results.json',protected)
    for name in ('fig6_reward_v8.py','run_fig6_reward_v8.py'):
        target=STAGE/'orchestration_source'/name;target.parent.mkdir(exist_ok=True);shutil.copy2(ROOT/name,target)
    atomic(STAGE/'orchestration_hashes.json',{n:sha(ROOT/n) for n in ('fig6_reward_v8.py','run_fig6_reward_v8.py')})
    cal=read(OLD/'results/nominal/seed_50/best/caliber.json')
    assert cal['ALPHA_IDLE']==10 and cal['EPISODES']==2000 and cal['SEED']==50 and cal['MACHINE_STATE_SF5_PAPER']
    assert read(OLD/'results/nominal/seed_50/progress.json')['status']=='complete'
    rng=random.Random(20261031);grid=list(itertools.product((100,150,200),(1.5,2.),(.9,.95)))
    cases=[]
    for i in range(30):
        j,d,u=rng.choice(grid);cases.append(dict(instance=i+1,seed=83001+i,case=dict(jnew=j,DDTH=d,U=u)))
    atomic(STAGE/'test_instances.json',cases)
    atomic(STAGE/'protocol.json',dict(experiment='Fig.6 reward ablation',method_version=8,
        paper_basis='Section V-C.2: separate reward trainings; 30 randomly generated test instances; Eq26 SP',
        X='EWT difference minus 10 times average machine idle increment',Y='EWT difference only',
        full_reward_model=str(OLD/'results/nominal/seed_50/best'),full_reward_training_reused=True,
        alpha0_fresh_start=True,seed=50,episodes_per_reward=2000,validation_every=100,
        selection='Each reward independently uses same fixed 15-instance validation; no test selection',
        test_instance_generator='Uniform random draw from published 12-setting nominal grid; generator seed20261031; job seeds83001..83030',
        test_distribution_certainty='Local declared reconstruction; paper only specifies 30 random instances, no exact seeds/settings',
        test_instances_sha256=sha(STAGE/'test_instances.json'),models_per_reward=1,
        ablation_only_difference='Training reward coefficient alpha10 vs alpha0; identical frozen simulator/trainer',
        inherited_uncertainties=read(FROZEN/'paper_v8_definitions.json')['interpretations'],
        no_paper_score_target=True,export='results_fig6.json, per-instance TTC/SP, bar plot and boxplot'))
def verify():
    assert all(sha(FROZEN/n)==h for n,h in read(STAGE/'source_v8_hashes.json').items())
    assert all(sha(ROOT/n)==h for n,h in read(STAGE/'protected_v8_results.json').items())
    assert all(sha(ROOT/n)==h for n,h in read(STAGE/'orchestration_hashes.json').items())
    assert sha(STAGE/'test_instances.json')==read(STAGE/'protocol.json')['test_instances_sha256']
def state(status,process=None,mode=None,**extra):
    atomic(STAGE/'pipeline_status.json',dict(status=status,method_version=8,experiment='Fig6',seed=50,
        episodes_per_model=2000,workers=([dict(pid=process.pid,family='nominal',mode=mode)] if process else []),
        full_reward=dict(alpha=10,training='complete',episodes=2000,reused=True),**extra))
def run(mode):
    log=(STAGE/f'{mode}.log').open('a',encoding='utf8')
    p=subprocess.Popen([sys.executable,'-u',str(WORKER),mode],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
        env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MAPPO_STRICT='1'),
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        while p.poll() is None:
            state('training' if mode=='train' else ('evaluating' if mode=='evaluate' else 'preflight'),p,mode)
            time.sleep(3)
        atomic(STAGE/f'{mode}_exit.json',dict(exit_code=p.returncode))
        if p.returncode:raise RuntimeError(f'{mode} failed with exit {p.returncode}; see {mode}.log')
    finally:
        if p.poll() is None:p.terminate()
        log.close()
def main():
    freeze()
    try:
        verify();run('preflight');run('validate')
        assert read(STAGE/'preflight_validation.json')['status']=='passed'
        atomic(STAGE/'training_gate.json',dict(status='passed',alpha0_actual_reward_verified=True,
            actors_and_critics_updated=True,full_reward_source_same=True,test_manifest_frozen=True))
        verify();run('train');verify();run('evaluate');verify()
        result=read(STAGE/'results_fig6.json');assert len(result['sp'])==30 and result['status']=='complete'
        state('complete',result_file=str(STAGE/'results_fig6.json'))
    except Exception as exc:state('failed',error=str(exc));raise
if __name__=='__main__':main()
