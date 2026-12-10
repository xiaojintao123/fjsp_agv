"""Paper-grounded v5 training and evaluation; separate from all earlier results."""
import os
os.environ['MAPPO_STRICT']='1'
from pathlib import Path
import argparse,hashlib,json,math,time
import numpy as np
import torch
import config,train_mappo as tm,agent.state_action as sa
from env.shop_env import ShopEnv
from composite_pdr import generate_composite_pdrs
from _eval_kit import load_agents
from paper_v5_protocol import configure,ProblemCycle,test_cases,FAMILIES
ROOT=Path(__file__).resolve().parent
DEFAULT_EXPERIMENT=('paper_execution_fix_20261029' if getattr(config,'METHOD_VERSION',5)>=6
                    else 'paper_definition_audit_20261028')
OUT=Path(os.environ.get('FJSP_V5_OUT',str(ROOT/'experiments'/DEFAULT_EXPERIMENT/'results')))
ROLES=('task','machine','agv')
CORE=['config.py','train_mappo.py','agent/state_action.py','env/shop_env.py','env/rescheduling.py',
      'env/job.py','env/machine.py','env/agv.py','composite_pdr.py','paper_v5_protocol.py','paper_v5_experiment.py']

def atomic(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    for attempt in range(50):
        try:tmp.replace(path);return
        except PermissionError:
            if attempt==49:raise
            time.sleep(.02)

def core_hash():
    h=hashlib.sha256()
    for name in CORE:h.update(name.encode());h.update((ROOT/name).read_bytes())
    return h.hexdigest()

def prepare():
    torch.set_num_threads(1)
    sa.set_ablations(())
    for module in (config,tm):
        module.ALPHA_IDLE=10.;module.POPART_ENABLED=True;module.ACTION_DIST='gaussian'
    assert config.MEMORY_SIZE==6400 and config.BATCH_SIZE==512 and config.UPDATE_EPOCHS==8

def model_score(agents,family,case,seeds,repeats=1):
    configure(family,case);sa.set_norm_training(False);rows=[]
    for seed in seeds:
        values=[]
        for repeat in range(repeats):
            config.EVALUATION_FUZZY_SEED=seed+1000000*repeat
            r=tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=seed,training=False,collect=False)
            if not r[-1]['done'] or not np.isfinite(r[0]):raise RuntimeError('Incomplete model evaluation')
            values.append(r[0])
        rows.append(values)
    config.EVALUATION_FUZZY_SEED=None
    return rows

def save(agents,dims,path,record):
    tm.MODEL_DIR=str(path);tm._save(agents,dims);config.save_caliber(str(path),record)

def train(family,seed,episodes,validation_every=100):
    prepare();cycle=ProblemCycle(family,seed);configure(family,cycle.case)
    torch.manual_seed(seed);np.random.seed(seed);sa._NORMS.clear()
    dest=OUT/family/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=False)
    dims=sa.get_state_dims();agents={k:tm.PPOAgent(dims[k],sa.CAND_W_DIM[k],name=k) for k in ROLES}
    buffers={k:tm.RolloutBuffer() for k in ROLES};best=float('inf');best_ep=None;updates=0;start=time.time()
    validation_cases=([dict(jnew=j,DDTH=1.5,U=.9) for j in (100,150,200)]
                      if family=='nominal' else test_cases(family))
    record=dict(SEED=seed,EPISODES=episodes,SOURCE_HASH=core_hash(),FAMILY=family,
        SCORE_AGG='minmax',SIGMOID_SCOPE='task_only',TASK_CANDIDATES_READY_ONLY=False,
        REQUIRE_READY_TASK=False,TASK_RELEASE_MOMENT='assign',SEAT_MODE='eatp',
        ACTION_DIST='gaussian',POPART_ENABLED=True,W_ADJ_VALUES=dict(config.W_ADJ_VALUES),
        PROBLEM_REFRESH='after_MUC_update',VALIDATION_SEEDS=list(range(61000,61005)),
        TEST_SEEDS=(list(range(20001,20006)) if family=='nominal' else list(range(62001,62011))),
        VALIDATION_CASES=validation_cases,TRAIN_JNEW_RANGE=[100,200])
    atomic(dest/'protocol.json',record)
    try:
        for ep in range(episodes):
            configure(family,cycle.case);sa.set_norm_training(True)
            tm.prepare_training_episode(agents,ep,episodes)
            problem=dict(index=cycle.index,seed=cycle.problem_seed,case=dict(cycle.case))
            r=tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=cycle.problem_seed)
            if not r[-1]['done'] or not np.isfinite(r[0]):raise RuntimeError('Incomplete training episode')
            if not np.isclose(r[-1]['reward_total'],r[-1]['reward_expected'],rtol=1e-8,atol=1e-5):raise RuntimeError('Reward mismatch')
            for role,b in zip(ROLES,r[2:5]):buffers[role].extend(b)
            did_update=len(buffers['task'])>=config.MEMORY_SIZE
            if did_update:
                for role,a in agents.items():a.update(buffers[role]);buffers[role].clear()
                updates+=1;cycle.after_update()
            row=dict(episode=ep+1,ttc=r[0],decisions=r[1],done=True,updates=updates,
                problem=problem,updated=did_update,seconds=time.time()-start)
            with (dest/'history.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
            if (ep+1)%validation_every==0 or ep+1==episodes:
                # Three fixed sizes, five independent instances per setting (Fig.5).
                validation=[np.array(model_score(agents,family,c,range(61000,61005))).mean()
                            for c in validation_cases]
                v=float(np.mean(validation))
                vr=dict(episode=ep+1,mean_ttc=v,case_mean_ttc=[float(x) for x in validation],cases=validation_cases)
                with (dest/'validation.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(vr)+'\n')
                configure(family,cycle.case)
                if v<best:best=v;best_ep=ep+1;save(agents,dims,dest/'best',dict(record,BEST_EPISODE=best_ep))
                save(agents,dims,dest/f'checkpoints/ep_{ep+1}',record)
                print(f'{family} seed={seed} ep={ep+1}/{episodes} val={v:.1f} best={best:.1f}',flush=True)
            elif (ep+1)%10==0:print(f'{family} ep={ep+1}/{episodes} updates={updates}',flush=True)
            atomic(dest/'progress.json',dict(status='training',episode=ep+1,total=episodes,
                best_episode=best_ep,best_validation_ttc=(best if math.isfinite(best) else None),updates=updates))
        configure(family,cycle.case);save(agents,dims,dest/'last',record)
        atomic(dest/'progress.json',dict(status='complete',episode=episodes,total=episodes,best_episode=best_ep,best_validation_ttc=best,updates=updates))
    except Exception as e:
        atomic(dest/'progress.json',dict(status='failed',error=str(e)));raise

def evaluate(family,seed):
    prepare();dest=OUT/family;model=dest/f'seed_{seed}/best'
    record=json.loads((model/'caliber.json').read_text(encoding='utf8'))
    if record['SOURCE_HASH']!=core_hash():raise RuntimeError('Source mismatch')
    agents=load_agents(str(model))[0];cases=test_cases(family)
    seeds=list(range(20001,20006)) if family=='nominal' else list(range(62001,62011))
    repeats=5 if family=='transport' else 1;baselines=[];models=[]
    for ci,c in enumerate(cases):
        configure(family,c);base=[]
        for p in generate_composite_pdrs()[:10]:
            instances=[]
            for sd in seeds:
                values=[]
                for repeat in range(repeats):
                    config.EVALUATION_FUZZY_SEED=sd+1000000*repeat
                    e=ShopEnv(seed=sd);v=e.run_episode(p.get_action)
                    if not e.done or not np.isfinite(v):raise RuntimeError('Incomplete baseline')
                    values.append(v)
                instances.append(values)
            base.append(instances)
        baselines.append(base);models.append(model_score(agents,family,c,seeds,repeats))
        atomic(dest/'evaluation_progress.json',dict(status='evaluating',completed_cases=ci+1,total_cases=len(cases)))
    b=np.array(baselines).mean(axis=-1);x=np.array(models).mean(axis=-1);sp=(b-x[:,None,:])/x[:,None,:]*100
    atomic(dest/'results.json',dict(family=family,source_hash=core_hash(),cases=cases,test_seeds=seeds,
        repetitions=repeats,baseline_ttc_repeats=baselines,model_ttc_repeats=models,
        baseline_ttc=b.tolist(),models={str(seed):dict(ttc=x.tolist(),sp=sp.tolist(),mean_sp=float(sp.mean()))},
        all_completed=True))
    atomic(dest/'evaluation_progress.json',dict(status='complete',completed_cases=len(cases),total_cases=len(cases)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','evaluate']);p.add_argument('--family',choices=FAMILIES,required=True)
    p.add_argument('--seed',type=int,default=50);p.add_argument('--episodes',type=int,default=2000)
    p.add_argument('--validation-every',type=int,default=100);a=p.parse_args()
    if a.mode=='train':train(a.family,a.seed,a.episodes,a.validation_every)
    else:evaluate(a.family,a.seed)
