"""Exact restart test covering replay wraparound, targets, optimizers and RNG."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
import v8_offpolicy_comparators as w

def same(x,y):
    if torch.is_tensor(x):return torch.equal(x,y)
    if isinstance(x,np.ndarray):return np.array_equal(x,y)
    if isinstance(x,dict):return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
    if isinstance(x,(list,tuple)):return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
    if hasattr(x,'getstate'):return x.getstate()==y.getstate()
    return x==y

def main(method):
    out=w.STAGE/f'{method.lower()}_recovery_check';cfg=dict(capacity=2000,batch=64,warmup=128,update_every=16)
    w.train(method,'nominal',seed=73,episodes=6,out=out/'full',cfg=cfg)
    w.train(method,'nominal',seed=73,episodes=6,out=out/'resumed',stop_after=3,cfg=cfg)
    w.train(method,'nominal',seed=73,episodes=6,out=out/'resumed',cfg=cfg)
    load=lambda folder:torch.load(out/folder/method/'nominal/seed_73/runtime_latest.pth',map_location='cpu',weights_only=False)
    a,b=load('full'),load('resumed')
    for key in ['spec','episode','best','best_ep','refresh_steps','cycle','learner','replay','norm','torch_rng','numpy_rng','python_rng']:
        assert same(a[key],b[key]),key
    assert a['learner']['updates']>0 and a['replay']['size']==cfg['capacity']
    history=lambda folder:[{k:v for k,v in json.loads(line).items() if k!='seconds'} for line in (out/folder/method/'nominal/seed_73/history.jsonl').read_text(encoding='utf8').splitlines()]
    assert history('full')==history('resumed')
    report=dict(status='passed',source_hash=w.SOURCE_HASH,full_episodes=6,split=[3,3],updates=a['learner']['updates'],
        bitwise_models_targets_optimizers_replay_norm_rng_equal=True,replay_wraparound_covered=True,history_equal_except_wall_time=True)
    w.d.atomic(w.STAGE/f'{method.lower()}_recovery_validation.json',report)
    print(report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['Park','Li'],required=True);a=p.parse_args();main(a.method)
