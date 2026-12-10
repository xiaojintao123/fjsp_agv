"""Versioned, reproducible training and Table IV comparison after correctness fixes."""
import os
os.environ['MAPPO_STRICT'] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
import config
import train_mappo as tm
import agent.state_action as sa
import composite_pdr as cp
from env.shop_env import ShopEnv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'experiments' / 'corrected_20261028'
GRID = tm.TABLE_IV_GRID
ROLES = ('task', 'machine', 'agv')


def atomic_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    temp.replace(path)


def configure():
    torch.set_num_threads(1)
    config.apply_paper_caliber(seat_mode='eatp')
    config.apply_disturbance(jnew=100, breakdown=False, rework=False, transport=False)
    cp.PDR_READY_ONLY = False
    sa.set_ablations(())


def source_hash():
    digest=hashlib.sha256()
    for name in ('config.py','train_mappo.py','agent/state_action.py','env/shop_env.py',
                 'env/job.py','env/machine.py','env/agv.py','composite_pdr.py','corrected_experiment.py'):
        digest.update(name.encode()); digest.update((ROOT/name).read_bytes())
    return digest.hexdigest()


def save(agents, dims, directory, record):
    tm.MODEL_DIR = str(directory)
    tm._save(agents, dims)
    config.save_caliber(str(directory), record)


def load(directory):
    from _eval_kit import load_agents
    return load_agents(str(directory))[0]


def train(seed, episodes, eval_every):
    configure(); torch.manual_seed(seed); np.random.seed(seed); sa._NORMS.clear()
    directory=OUT/f'seed_{seed}'; directory.mkdir(parents=True,exist_ok=False)
    dims=sa.get_state_dims()
    agents={k:tm.PPOAgent(dims[k],sa.CAND_W_DIM[k],name=k) for k in ROLES}
    buffers={k:tm.RolloutBuffer() for k in ROLES}
    record=dict(SCORE_AGG='minmax',SIGMOID_SCOPE='task_only',
                TASK_CANDIDATES_READY_ONLY=False,REQUIRE_READY_TASK=False,
                TASK_RELEASE_MOMENT='assign',SEAT_MODE='eatp',ACTION_DIST='gaussian',
                POPART_ENABLED=True,W_ADJ_VALUES=dict(config.W_ADJ_VALUES),
                SEED=seed,EPISODES=episodes,SOURCE_HASH=source_hash(),TRAIN_STRATIFY='table4',
                TRAIN_SEEDS=[100000,100000+episodes-1],VALIDATION_SEEDS=[11000],TEST_SEEDS=list(range(20001,20006)))
    atomic_json(directory/'protocol.json',record)
    best=float('inf'); best_ep=None; history=[]; updates=0; started=time.time()
    try:
        for ep in range(episodes):
            j,d,u=GRID[ep%len(GRID)]
            config.apply_disturbance(jnew=j,ddth=d,utilization=u,breakdown=False,rework=False,transport=False)
            sa.set_norm_training(True); tm.prepare_training_episode(agents,ep,episodes)
            ttc,nd,*rest=tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=100000+ep)
            tb,mb,ab,info=rest
            if not info['done']:
                raise RuntimeError(f'Incomplete rollout at episode {ep+1}: {info["completed_jobs"]}/{info["n_jobs"]}')
            if not np.isclose(info['reward_total'],info['reward_expected'],rtol=1e-8,atol=1e-5):
                raise RuntimeError('Reward accounting mismatch')
            for k,b in zip(ROLES,(tb,mb,ab)): buffers[k].extend(b)
            stats={}
            if len(buffers['task'])>=config.MEMORY_SIZE:
                for k,a in agents.items():
                    stats[k]=a.update(buffers[k]);buffers[k].clear()
                updates+=1
            row=dict(episode=ep+1,ttc=ttc,decisions=nd,done=True,updates=updates,
                     lr=agents['task'].opt_actor.param_groups[0]['lr'],seconds=time.time()-started)
            history.append(row)
            with (directory/'history.jsonl').open('a',encoding='utf8') as stream: stream.write(json.dumps(row)+'\n')
            if (ep+1)%eval_every==0 or ep+1==episodes:
                val,cells=tm.evaluate_policy_grid(agents['task'],agents['machine'],agents['agv'],GRID,[11000])
                if not np.isfinite(val): raise RuntimeError('Validation did not finish')
                if val<best:
                    best=val;best_ep=ep+1;save(agents,dims,directory/'best',dict(record,BEST_EPISODE=best_ep))
                atomic_json(directory/'progress.json',dict(status='training',episode=ep+1,total=episodes,
                            best_validation_ttc=best,best_episode=best_ep,seconds=time.time()-started))
                print(f'seed={seed} ep={ep+1}/{episodes} train_ttc={ttc:.1f} validation={val:.1f} best={best:.1f}',flush=True)
            elif (ep+1)%10==0:
                print(f'seed={seed} ep={ep+1}/{episodes} mean10={np.mean([x["ttc"] for x in history[-10:]]):.1f} updates={updates}',flush=True)
        save(agents,dims,directory/'last',record)
        atomic_json(directory/'progress.json',dict(status='complete',episode=episodes,total=episodes,
                    best_validation_ttc=best,best_episode=best_ep,seconds=time.time()-started))
    except Exception as exc:
        atomic_json(directory/'progress.json',dict(status='failed',error=str(exc),episode=len(history),total=episodes))
        raise


def evaluate(seeds):
    configure(); OUT.mkdir(parents=True,exist_ok=True)
    test_seeds=list(range(20001,20006));pdrs=cp.generate_composite_pdrs()[:10]
    baseline=np.zeros((12,10,5));baseline_done=np.zeros((12,10,5),dtype=bool)
    for gi,(j,d,u) in enumerate(GRID):
        config.apply_disturbance(jnew=j,ddth=d,utilization=u,breakdown=False,rework=False,transport=False)
        for ri,p in enumerate(pdrs):
            for si,sd in enumerate(test_seeds):
                env=ShopEnv(seed=sd);baseline[gi,ri,si]=env.run_episode(p.get_action);baseline_done[gi,ri,si]=env.done
        print(f'baseline grid {gi+1}/12 completion={baseline_done[gi].sum()}/50',flush=True)
    if not baseline_done.all():
        atomic_json(OUT/'baseline_failures.json',dict(done=baseline_done.tolist()))
        raise RuntimeError('Incomplete baseline schedules; SP will not be reported')
    result=dict(source_hash=source_hash(),grid=GRID,test_seeds=test_seeds,training_seeds=seeds,
                baseline_ttc=baseline.tolist(),baseline_done=baseline_done.tolist(),models={})
    all_sp=[]
    for seed in seeds:
        saved=json.loads((OUT/f'seed_{seed}'/'best'/'caliber.json').read_text(encoding='utf8'))
        if saved['SOURCE_HASH'] != source_hash():
            raise RuntimeError('Source changed since training; use the frozen snapshot')
        ags=load(OUT/f'seed_{seed}'/'best');values=[];done=[]
        for j,d,u in GRID:
            config.apply_disturbance(jnew=j,ddth=d,utilization=u,breakdown=False,rework=False,transport=False)
            row=[];flags=[]
            for sd in test_seeds:
                r=tm.collect_episode(ags['task'],ags['machine'],ags['agv'],seed=sd,training=False,collect=False)
                row.append(r[0]);flags.append(r[-1]['done'])
            values.append(row);done.append(flags)
        if not np.all(done): raise RuntimeError(f'Incomplete MAPPO evaluation: {seed}')
        x=np.asarray(values);sp=(baseline-x[:,None,:])/x[:,None,:]*100
        all_sp.append(sp)
        result['models'][str(seed)]=dict(ttc=values,done=done,sp=sp.tolist(),mean_sp=float(sp.mean()))
        atomic_json(OUT/'table_iv.json',result)
        print(f'seed {seed} mean SP={sp.mean():.2f}%',flush=True)
    mean_sp=np.mean(all_sp,axis=0)
    result['summary']=dict(mean_sp=float(mean_sp.mean()),per_grid=mean_sp.mean(axis=(1,2)).tolist(),
                           per_baseline=mean_sp.mean(axis=(0,2)).tolist(),
                           seed_means=[float(a.mean()) for a in all_sp],
                           seed_std=float(np.std([a.mean() for a in all_sp],ddof=1)),
                           all_completed=True)
    atomic_json(OUT/'table_iv.json',result)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['train','evaluate'])
    ap.add_argument('--seed',type=int,default=50);ap.add_argument('--episodes',type=int,default=600)
    ap.add_argument('--eval-every',type=int,default=100);ap.add_argument('--seeds',type=int,nargs='+',default=[50,51,52,53,54])
    args=ap.parse_args()
    if args.mode=='train':train(args.seed,args.episodes,args.eval_every)
    else:evaluate(args.seeds)
