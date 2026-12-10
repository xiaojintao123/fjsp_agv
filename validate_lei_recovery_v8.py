"""Restart equivalence for all four Lei agents and admission trajectories."""
import json
from pathlib import Path
import numpy as np
import torch
import v8_lei_train as w

def same(x,y):
    if torch.is_tensor(x):return torch.equal(x,y)
    if isinstance(x,np.ndarray):return np.array_equal(x,y)
    if isinstance(x,dict):return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
    if isinstance(x,(tuple,list)):return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
    if hasattr(x,'getstate'):return x.getstate()==y.getstate()
    return x==y

def main():
    out=w.worker.d.STAGE/'lei_recovery_check'
    w.train(73,out/'full',episodes=8,validation_every=100)
    w.train(73,out/'resumed',episodes=8,validation_every=100,stop_after=4)
    w.train(73,out/'resumed',episodes=8,validation_every=100)
    load=lambda label:torch.load(out/label/'nominal/seed_73/runtime_latest.pth',map_location='cpu',weights_only=False)
    a,b=load('full'),load('resumed')
    for key in ['record','dims','episode','best','best_ep','updates','cycle','norm','torch_rng','numpy_rng','buffers','agents']:
        assert same(a[key],b[key]),key
    assert a['updates']>0 and len(a['agents'])==4
    def history(label):return [{k:v for k,v in json.loads(line).items() if k!='seconds'} for line in (out/label/'nominal/seed_73/history.jsonl').read_text(encoding='utf8').splitlines()]
    assert history('full')==history('resumed')
    result=dict(status='passed',adapter_hash=w.worker.ADAPTER_HASH,driver_hash=w.DRIVER_HASH,episodes=8,split=[4,4],
        updates=a['updates'],four_agents_bitwise_equal=True,optimizer_buffers_norm_torch_numpy_rng_equal=True,admission_history_equal=True)
    w.ex.atomic(w.worker.d.STAGE/'lei_recovery_validation.json',result)
    print(result,flush=True)

if __name__=='__main__':main()
