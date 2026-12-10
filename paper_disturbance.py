"""Family-specific Fig.7 training and paired evaluations using paper rescheduling."""
import os
os.environ['MAPPO_STRICT']='1'
from pathlib import Path
import argparse,hashlib,json,time,subprocess,sys
import numpy as np
import torch
import config,train_mappo as tm,agent.state_action as sa
from env.shop_env import ShopEnv
from composite_pdr import generate_composite_pdrs
from _eval_kit import load_agents
from corrected_experiment import atomic_json

ROOT=Path(__file__).resolve().parent
OUT=Path(os.environ.get('FJSP_FIG7_OUT',str(ROOT/'experiments'/'fig7_v3')))
ROLES=('task','machine','agv')

def cases(family):
    if family=='breakdown':return [dict(jnew=j,Ag=a) for a in (.025,.05) for j in (100,150,200)]
    if family=='rework':return [dict(jnew=j,JRP=p) for p in (.03,.06) for j in (100,150,200)]
    return [dict(jnew=j) for j in (100,150,200)]

def set_case(family,c):
    config.apply_disturbance(jnew=c['jnew'],Ag=c.get('Ag',.025),JRP=c.get('JRP',.03),
        ddth=1.5,utilization=.9,breakdown=family=='breakdown',rework=family=='rework',transport=False)
    config.MAPPO_FUZZY_AMP=.1;config.MAPPO_FUZZY_PROB=.1

def prepare():
    torch.set_num_threads(1);config.apply_paper_caliber(seat_mode='eatp');sa.set_ablations(())

def core_hash():
    h=hashlib.sha256()
    for name in ['config.py','train_mappo.py','agent/state_action.py','env/shop_env.py','env/rescheduling.py',
                 'env/job.py','env/machine.py','env/agv.py','composite_pdr.py','paper_disturbance.py']:
        h.update(name.encode());h.update((ROOT/name).read_bytes())
    return h.hexdigest()

def score(agents,family,case,seeds):
    set_case(family,case);sa.set_norm_training(False);rows=[]
    for seed in seeds:
        r=tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=seed,training=False,collect=False)
        if not r[-1]['done']:raise RuntimeError(f'Incomplete {family} evaluation, seed={seed}')
        rows.append(r[0])
    return rows

def save(agents,dims,path,record):
    tm.MODEL_DIR=str(path);tm._save(agents,dims);config.save_caliber(str(path),record)

def train(family,seed,episodes):
    prepare();set_case(family,cases(family)[0]);torch.manual_seed(seed);np.random.seed(seed);sa._NORMS.clear()
    dest=OUT/family/f'seed_{seed}';dest.mkdir(parents=True,exist_ok=False)
    dims=sa.get_state_dims();agents={k:tm.PPOAgent(dims[k],sa.CAND_W_DIM[k],name=k) for k in ROLES}
    buffers={k:tm.RolloutBuffer() for k in ROLES}
    record=dict(SCORE_AGG='minmax',SIGMOID_SCOPE='task_only',TASK_CANDIDATES_READY_ONLY=False,
        REQUIRE_READY_TASK=False,TASK_RELEASE_MOMENT='assign',SEAT_MODE='eatp',ACTION_DIST='gaussian',
        POPART_ENABLED=True,W_ADJ_VALUES=dict(config.W_ADJ_VALUES),SOURCE_HASH=core_hash(),FAMILY=family,
        SEED=seed,EPISODES=episodes,TRAIN_CASES=cases(family),VALIDATION_SEEDS=[61000],TEST_SEEDS=list(range(62001,62011)))
    atomic_json(dest/'protocol.json',record);best=float('inf');best_ep=None;updates=0;start=time.time()
    try:
        for ep in range(episodes):
            set_case(family,cases(family)[ep%len(cases(family))]);sa.set_norm_training(True)
            tm.prepare_training_episode(agents,ep,episodes)
            r=tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=100000+ep)
            if not r[-1]['done']:raise RuntimeError(f'Incomplete training episode={ep+1}, jobs={r[-1]["completed_jobs"]}/{r[-1]["n_jobs"]}')
            if not np.isclose(r[-1]['reward_total'],r[-1]['reward_expected'],rtol=1e-8,atol=1e-5):raise RuntimeError('Reward mismatch')
            for k,b in zip(ROLES,r[2:5]):buffers[k].extend(b)
            if len(buffers['task'])>=config.MEMORY_SIZE:
                for k,a in agents.items():a.update(buffers[k]);buffers[k].clear()
                updates+=1
            with (dest/'history.jsonl').open('a') as f:f.write(json.dumps(dict(episode=ep+1,ttc=r[0],decisions=r[1],done=True,seconds=time.time()-start,updates=updates))+'\n')
            if (ep+1)%100==0 or ep+1==episodes:
                values=[score(agents,family,c,[61000])[0] for c in cases(family)];v=float(np.mean(values))
                if v<best:
                    best=v;best_ep=ep+1;save(agents,dims,dest/'best',dict(record,BEST_EPISODE=best_ep))
                atomic_json(dest/'progress.json',dict(status='training',episode=ep+1,total=episodes,best_episode=best_ep,best_ttc=best))
                print(f'{family} seed={seed} ep={ep+1}/{episodes} validation={v:.1f} best={best:.1f}',flush=True)
            elif (ep+1)%10==0:print(f'{family} seed={seed} ep={ep+1}/{episodes}',flush=True)
        save(agents,dims,dest/'last',record)
        atomic_json(dest/'progress.json',dict(status='complete',episode=episodes,total=episodes,best_episode=best_ep,best_ttc=best))
    except Exception as exc:
        atomic_json(dest/'progress.json',dict(status='failed',error=str(exc)));raise

def evaluate(family,seeds):
    prepare();baseline=[];results={};test=list(range(62001,62011))
    for c in cases(family):
        set_case(family,c);row=[]
        for p in generate_composite_pdrs()[:10]:
            values=[]
            for sd in test:
                e=ShopEnv(seed=sd);v=e.run_episode(p.get_action)
                if not e.done:raise RuntimeError(f'Incomplete baseline {family}, case={c}, seed={sd}')
                values.append(v)
            row.append(values)
        baseline.append(row);print(f'baseline {family} {c}',flush=True)
    b=np.array(baseline)
    for seed in seeds:
        md=OUT/family/f'seed_{seed}/best';record=json.loads((md/'caliber.json').read_text(encoding='utf8'))
        if record['SOURCE_HASH']!=core_hash():raise RuntimeError('Source mismatch')
        agents=load_agents(str(md))[0];x=np.array([score(agents,family,c,test) for c in cases(family)])
        sp=(b-x[:,None,:])/x[:,None,:]*100
        results[str(seed)]=dict(ttc=x.tolist(),sp=sp.tolist(),mean_sp=float(sp.mean()))
    atomic_json(OUT/family/'fig7_results.json',dict(source_hash=core_hash(),family=family,cases=cases(family),
        test_seeds=test,baseline_ttc=baseline,models=results,all_completed=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','evaluate']);p.add_argument('--family',choices=['breakdown','rework','transport'],required=True)
    p.add_argument('--seed',type=int,default=50);p.add_argument('--seeds',type=int,nargs='+',default=[50,51,52]);p.add_argument('--episodes',type=int,default=600)
    a=p.parse_args()
    if a.mode=='train':train(a.family,a.seed,a.episodes)
    else:evaluate(a.family,a.seeds)
