"""Evaluate each finished training seed independently; reuse verified paired baselines."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'experiments'/'corrected_20261028'
SEEDS=list(range(50,55))


def worker(seed):
    import numpy as np
    import corrected_experiment as ce
    ce.configure()
    record=json.loads((OUT/f'seed_{seed}/best/caliber.json').read_text(encoding='utf8'))
    if record['SOURCE_HASH']!=ce.source_hash():raise RuntimeError('Core source changed')
    agents=ce.load(OUT/f'seed_{seed}/best')
    baseline=json.loads((OUT/'baseline_gate.json').read_text(encoding='utf8'))
    if baseline['source_hash']!=ce.source_hash() or not baseline['all_completed']:
        raise RuntimeError('Baseline provenance mismatch')
    ttcs=[];flags=[]
    for gi,(j,d,u) in enumerate(ce.GRID):
        ce.config.apply_disturbance(jnew=j,ddth=d,utilization=u,breakdown=False,rework=False,transport=False)
        row=[];ok=[]
        for sd in range(20001,20006):
            result=ce.tm.collect_episode(agents['task'],agents['machine'],agents['agv'],
                                         seed=sd,training=False,collect=False)
            row.append(result[0]);ok.append(result[-1]['done'])
        if not all(ok):raise RuntimeError(f'Incomplete evaluation seed={seed}, grid={gi}')
        ttcs.append(row);flags.append(ok)
        print(f'evaluation seed={seed} grid={gi+1}/12',flush=True)
    x=np.asarray(ttcs);b=np.asarray(baseline['ttc'])
    sp=(b-x[:,None,:])/x[:,None,:]*100
    ce.atomic_json(OUT/f'eval_seed_{seed}.json',dict(ttc=ttcs,done=flags,sp=sp.tolist(),
                   mean_sp=float(sp.mean()),source_hash=ce.source_hash()))


def monitor():
    pending=set(SEEDS);processes={};streams={}
    while pending or any(p.poll() is None for p in processes.values()):
        for seed in list(pending):
            path=OUT/f'seed_{seed}/progress.json'
            if not path.exists():continue
            state=json.loads(path.read_text(encoding='utf8'))
            if state['status']=='failed':raise RuntimeError(f'Training {seed} failed: {state}')
            if state['status']=='complete':
                streams[seed]=(OUT/f'parallel_eval_{seed}.log').open('w',encoding='utf8')
                processes[seed]=subprocess.Popen([sys.executable,'-u',__file__,'--worker',str(seed)],
                    cwd=ROOT,stdout=streams[seed],stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                pending.remove(seed)
                print(f'Started evaluation for seed {seed}',flush=True)
        for seed,p in processes.items():
            if p.poll() not in (None,0):raise RuntimeError(f'Evaluation {seed} failed')
        time.sleep(10)
    for f in streams.values():f.close()
    import numpy as np
    import corrected_experiment as ce
    baseline=json.loads((OUT/'baseline_gate.json').read_text(encoding='utf8'))
    models={str(s):json.loads((OUT/f'eval_seed_{s}.json').read_text(encoding='utf8')) for s in SEEDS}
    stack=np.array([models[str(s)]['sp'] for s in SEEDS]);mean=stack.mean(axis=0)
    result=dict(source_hash=ce.source_hash(),evaluation_source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                grid=ce.GRID,test_seeds=list(range(20001,20006)),training_seeds=SEEDS,
                baseline_ttc=baseline['ttc'],baseline_done=np.ones((12,10,5),dtype=bool).tolist(),models=models,
                summary=dict(mean_sp=float(mean.mean()),per_grid=mean.mean(axis=(1,2)).tolist(),
                             per_baseline=mean.mean(axis=(0,2)).tolist(),seed_means=stack.mean(axis=(1,2,3)).tolist(),
                             seed_std=float(stack.mean(axis=(1,2,3)).std(ddof=1)),all_completed=True))
    ce.atomic_json(OUT/'parallel_table_iv.json',result)
    print('Parallel Table IV evaluation completed.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',type=int)
    args=parser.parse_args()
    if args.worker is not None:worker(args.worker)
    else:monitor()
