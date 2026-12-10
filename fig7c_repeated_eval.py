"""Fig.7(c): five transport realizations of each fixed instance, without retraining.

Use the exact frozen v3 environment and actors. The evaluation adapter changes
only the independent fuzzy RNG immediately after reset, before any movement.
"""
from pathlib import Path
import argparse,hashlib,json,math,os,shutil,subprocess,sys,time
os.environ['MAPPO_STRICT']='1'
ROOT=Path(os.environ.get('FJSP_PROJECT_ROOT',Path(__file__).resolve().parent))
STAGE=ROOT/'experiments/paper_followup_20261028'
SOURCE=STAGE/'disturbance_source'
OUT=STAGE/'fig7c_repeat5'
MODEL=STAGE/'fig7_v3/transport/seed_50/best'
sys.path.insert(0,str(SOURCE))
import numpy as np
import paper_disturbance as pd
import env.agv as agv_module
from env.shop_env import ShopEnv as FrozenEnv
TEST_SEEDS=list(range(62001,62011))
REPEATS=5

def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def write(path,data):
    # Windows readers/antivirus can briefly deny replacing an open destination.
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    for attempt in range(50):
        try:tmp.replace(path);return
        except PermissionError:
            if attempt==49:raise
            time.sleep(.02)
def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def fuzzy_seed(instance_seed,repeat):return instance_seed+repeat*1000000

def fingerprint(env):
    rows=[]
    for j in list(env.jobs)+list(env.future_jobs):
        rows.append(dict(id=j.job_id,arrival=j.arrival_time,due=j.due_date,weight=j.weight,
                         operations=j.operations))
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()

class RepeatedTransportEnv(FrozenEnv):
    realization_seed=None
    last_env=None

    def reset(self):
        result=super().reset()
        # Frozen reset creates jobs and events; no AGV trip has started yet.
        assert self.current_time==0 and all(a.current_task is None for a in self.agvs)
        seed=self.seed if self.realization_seed is None else self.realization_seed
        agv_module.set_fuzzy(self.cfg.MAPPO_FUZZY_AMP,self.cfg.MAPPO_FUZZY_PROB,seed)
        self.instance_fingerprint=fingerprint(self)
        RepeatedTransportEnv.last_env=self
        return result

def prepare(jnew):
    assert Path(pd.__file__).resolve().parent==SOURCE.resolve(), 'Wrong source imported'
    pd.prepare();pd.set_case('transport',dict(jnew=jnew))
    assert pd.core_hash()==read(MODEL/'caliber.json')['SOURCE_HASH'], 'Frozen source/model mismatch'
    pd.tm.ShopEnv=RepeatedTransportEnv

def aggregate(baseline,model):
    b=np.asarray(baseline,dtype=float).mean(axis=-1)
    x=np.asarray(model,dtype=float).mean(axis=-1)
    if not (np.isfinite(b).all() and np.isfinite(x).all() and (x>0).all()):
        raise ValueError('Invalid repeated costs')
    return b,x,(b-x[None,:])/x[None,:]*100

def verify():
    prepare(4)
    hashes=[];factors=[]
    for repeat in (0,1,1):
        RepeatedTransportEnv.realization_seed=fuzzy_seed(62001,repeat)
        e=RepeatedTransportEnv(seed=62001);e.reset()
        hashes.append(e.instance_fingerprint)
        factors.append([agv_module._fuzzy_factor() for _ in range(500)])
    assert len(set(hashes))==1, 'Fuzzy repeats changed job instances'
    assert factors[0]!=factors[1] and factors[1]==factors[2], 'Fuzzy seed separation/replay failed'
    p=pd.generate_composite_pdrs()[0]
    RepeatedTransportEnv.realization_seed=62001
    a=RepeatedTransportEnv(seed=62001);x=a.run_episode(p.get_action)
    b=FrozenEnv(seed=62001);y=b.run_episode(p.get_action)
    assert a.done and b.done and x==y, 'Adapter changes repeat-zero simulation'
    # Mean costs first: mean([2,8]) / mean([1,4]) - 1 = 100%.
    bb,xx,sp=aggregate([[[2,8,2,8,5]]],[[1,4,1,4,2.5]])
    assert sp.item()==100 and bb.item()==5 and xx.item()==2.5
    # Ratios of unequal pairs must not be averaged instead of the costs.
    _,_,sp=aggregate([[[2,9,2,9,5.5]]],[[1,3,1,3,2]])
    assert sp.item()==175 and not np.isclose(sp.item(),np.mean([100,200,100,200,175]))
    result=dict(status='passed',checks=['fixed job/arrival fingerprint','independent fuzzy randomness',
        'same-seed replay','repeat-zero matches original simulation','mean TTC before SP'])
    print(json.dumps(result),flush=True)
    return result

def worker(jnew):
    prepare(jnew)
    agents=pd.load_agents(str(MODEL))[0]
    pd.set_case('transport',dict(jnew=jnew));pd.sa.set_norm_training(False)
    old=read(STAGE/'fig7_v3/transport/fig7_results.json')
    ci=[c['jnew'] for c in old['cases']].index(jnew)
    fingerprints={};completed=0;baseline=[];model=[];start=time.time()
    policies=pd.generate_composite_pdrs()[:10]
    def check(env,seed,cost):
        nonlocal completed
        if not env.done or not math.isfinite(cost):raise RuntimeError('Incomplete or nonfinite schedule')
        fp=env.instance_fingerprint
        if seed in fingerprints:assert fingerprints[seed]==fp, 'Instance changed between repeats/methods'
        else:fingerprints[seed]=fp
        completed+=1
        write(OUT/f'progress_{jnew}.json',dict(status='running',completed=completed,total=550,
                                             elapsed_seconds=time.time()-start))
        return float(cost)
    for ri,p in enumerate(policies):
        instances=[]
        for ii,seed in enumerate(TEST_SEEDS):
            values=[]
            for repeat in range(REPEATS):
                RepeatedTransportEnv.realization_seed=fuzzy_seed(seed,repeat)
                e=RepeatedTransportEnv(seed=seed);cost=e.run_episode(p.get_action)
                values.append(check(e,seed,cost))
                if repeat==0:
                    assert np.isclose(cost,old['baseline_ttc'][ci][ri][ii],rtol=1e-12,atol=1e-8), 'Original baseline not reproduced'
            instances.append(values)
        baseline.append(instances)
        write(OUT/f'baseline_partial_{jnew}.json',dict(ttc=baseline,fingerprints=fingerprints))
        print(f'jnew={jnew} R{ri+1} complete ({completed}/550)',flush=True)
    for ii,seed in enumerate(TEST_SEEDS):
        values=[]
        for repeat in range(REPEATS):
            RepeatedTransportEnv.realization_seed=fuzzy_seed(seed,repeat)
            r=pd.tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=seed,
                                    training=False,collect=False)
            cost=r[0];values.append(check(RepeatedTransportEnv.last_env,seed,cost))
            if repeat==0:
                assert np.isclose(cost,old['models']['50']['ttc'][ci][ii],rtol=1e-12,atol=1e-8), 'Original model not reproduced'
        model.append(values)
    b,x,sp=aggregate(baseline,model)
    result=dict(jnew=jnew,instance_seeds=TEST_SEEDS,repetitions=REPEATS,
        fuzzy_seeds=[[fuzzy_seed(seed,r) for r in range(REPEATS)] for seed in TEST_SEEDS],
        instance_fingerprints=fingerprints,baseline_ttc_repeats=baseline,model_ttc_repeats=model,
        baseline_ttc=b.tolist(),model_ttc=x.tolist(),sp=sp.tolist(),all_completed=True,
        original_repeat_zero_reproduced=True,schedules_completed=completed,source_hash=pd.core_hash(),
        evaluation_source_hash=file_hash(__file__),elapsed_seconds=time.time()-start)
    assert completed==550 and len(fingerprints)==10
    write(OUT/f'case_{jnew}.json',result)
    write(OUT/f'progress_{jnew}.json',dict(status='complete',completed=completed,total=550))
    print(f'jnew={jnew} all 550 schedules complete.',flush=True)

def combine():
    rows=[read(OUT/f'case_{j}.json') for j in (100,150,200)]
    for row in rows:
        assert row['all_completed'] and row['schedules_completed']==550
        assert row['original_repeat_zero_reproduced'] and row['source_hash']==pd.core_hash()
        assert row['evaluation_source_hash']==file_hash(OUT/'evaluation_snapshot.py')
        assert np.asarray(row['baseline_ttc_repeats']).shape==(10,10,5)
        assert np.asarray(row['model_ttc_repeats']).shape==(10,5)
        b,x,sp=aggregate(row['baseline_ttc_repeats'],row['model_ttc_repeats'])
        np.testing.assert_allclose(b,row['baseline_ttc'],rtol=0,atol=0)
        np.testing.assert_allclose(x,row['model_ttc'],rtol=0,atol=0)
        np.testing.assert_allclose(sp,row['sp'],rtol=0,atol=0)
    old=read(STAGE/'fig7_v3/transport/fig7_results.json')
    result=dict(source_hash=pd.core_hash(),evaluation_source_hash=file_hash(OUT/'evaluation_snapshot.py'),
        family='transport',cases=[dict(jnew=r['jnew']) for r in rows],test_seeds=TEST_SEEDS,
        repetitions_per_instance=5,aggregation='SP from separately averaged TTCs, then mean over instances/rules',
        baseline_ttc=[r['baseline_ttc'] for r in rows],
        models={'50':dict(ttc=[r['model_ttc'] for r in rows],sp=[r['sp'] for r in rows],
                         mean_sp=float(np.mean([r['sp'] for r in rows])))},
        all_completed=True,baseline_schedules=1500,model_schedules=150,
        previous_single_run_mean_sp=old['models']['50']['mean_sp'])
    write(OUT/'fig7_results.json',result)
    validation=dict(status='passed',repetitions_per_instance=5,instances=30,
        baseline_schedules_completed=1500,model_schedules_completed=150,
        all_original_330_costs_reproduced=True,instance_fingerprints_stable=True,
        all_1650_schedules_completed=True,aggregation_recomputed=True,
        frozen_model_source_hash=pd.core_hash(),evaluation_source_hash=result['evaluation_source_hash'])
    write(OUT/'validation.json',validation)
    return result

def run():
    OUT.mkdir(exist_ok=False)
    checks=verify();write(OUT/'verification.json',checks)
    shutil.copy2(__file__,OUT/'evaluation_snapshot.py')
    files={f.name:file_hash(f) for f in MODEL.iterdir() if f.is_file()}
    write(OUT/'protocol.json',dict(training_seed=50,best_episode=400,repetitions=5,
        instance_seeds=TEST_SEEDS,fuzzy_seed_rule='instance_seed + repeat_index * 1000000; repeat index 0..4',
        aggregation='average five TTCs per method/instance, then SP=(baseline_mean-model_mean)/model_mean*100',
        fixed_instance_fields='initial and future jobs: ids, arrivals, due dates, weights, operations and processing times',
        fuzzy_amp=.1,fuzzy_prob=.1,DDTH=1.5,U=.9,source_hash=pd.core_hash(),
        evaluation_source_hash=file_hash(OUT/'evaluation_snapshot.py'),model_file_hashes=files,
        note='Same seed list across methods is a reproducibility choice; it does not couple perturbations to identical physical trips.'))
    prior=OUT/'prior_reports';prior.mkdir()
    for name in ['论文后续实验结果-2026-10-28.md','Fig7-专项扰动比较-2026-10-28.png',
                 'Fig7c-模糊运输主实验-2026-10-28.md','Fig7c-模糊运输主实验-2026-10-28.png']:
        f=ROOT.parent/'output'/name
        if f.exists():shutil.copy2(f,prior/name)
    shutil.copy2(STAGE/'summary.json',prior/'summary_single_run.json')
    workers=[]
    try:
        for j in (100,150,200):
            log=(OUT/f'case_{j}.log').open('w',encoding='utf8')
            p=subprocess.Popen([sys.executable,'-u',str(OUT/'evaluation_snapshot.py'),'worker','--jnew',str(j)],
                cwd=ROOT,env=dict(os.environ,FJSP_PROJECT_ROOT=str(ROOT)),stdout=log,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            workers.append((j,p,log))
        while True:
            progress={}
            for j,p,log in workers:
                if p.poll() not in (None,0):raise RuntimeError(f'jnew={j} evaluation failed; see log')
                f=OUT/f'progress_{j}.json';progress[str(j)]=read(f)['completed'] if f.exists() else 0
            write(OUT/'status.json',dict(status='evaluating',progress=progress,total=1650))
            if all(p.poll() is not None for _,p,_ in workers):break
            time.sleep(5)
        result=combine()
        assert files=={f.name:file_hash(f) for f in MODEL.iterdir() if f.is_file()}, 'Model files changed'
        write(OUT/'status.json',dict(status='complete',schedules_completed=1650,
            baseline_schedules=1500,model_schedules=150,mean_sp=result['models']['50']['mean_sp']))
        print(json.dumps(dict(status='complete',mean_sp=result['models']['50']['mean_sp'])),flush=True)
    except Exception as e:
        write(OUT/'status.json',dict(status='failed',error=str(e)))
        for _,p,_ in workers:
            if p.poll() is None:p.terminate()
        raise
    finally:
        for _,_,log in workers:log.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['verify','run','worker'])
    parser.add_argument('--jnew',type=int,choices=[100,150,200]);a=parser.parse_args()
    if a.mode=='verify':verify()
    elif a.mode=='worker':worker(a.jnew)
    else:run()
