"""Post-hoc score sensitivity on fixed-stride existing caches, no rollouts."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

from .runner import torch_runtime
from .atomic_io import atomic_json
from .paired_common import fingerprint, digest


def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))


def run(root):
    root=Path(root).resolve();plan=read(root/'plan.json');torch=torch_runtime()
    from .train_task_work_paired import load_model
    rows=[]
    for window in plan['windows']:
        seed=window['seed'];directory=Path(plan['parent'])/'models'/'task_work'/f'seed_{seed}'
        def cp(ep):return directory/('step0.pt' if not ep else f'checkpoint_{ep:03d}.pt')
        payloads={b:torch.load(cp(ep),map_location='cpu',weights_only=False) for b,ep in [('0',window['before']),('1',window['after'])]}
        models={}
        for bits in ('00','01','10','11'):
            model,_=load_model(payloads[bits[0]],'task_work')
            state=dict(model.state_dict());state['task_actor.work_weight']=payloads[bits[1]]['state_dict']['task_actor.work_weight']
            model.load_state_dict(state);model.eval();models[bits]=model
        frozen={b:fingerprint(m.state_dict()) for b,m in models.items()}
        inputs=[];source_hashes={}
        for job in window['replays']:
            path=root/'credit'/f"s{seed}_e{job['episode']:03d}_cache.jsonl.gz"
            source_hashes[str(path)]=digest(path)
            with gzip.open(path,'rt',encoding='utf-8') as f:
                for index,line in enumerate(f):
                    if index%25:continue  # Fixed before looking at score sensitivity.
                    d=json.loads(line)['decision'];legal=[i for i,b in enumerate(d['task_mask']) if b]
                    if len(legal)<2:continue
                    raw=d['task_work_minutes']
                    if max(raw[i] for i in legal)-min(raw[i] for i in legal)<1e-8:continue
                    inputs.append((job['episode'],index,d,legal))
        stats={bits:[] for bits in models}
        for ep,index,d,legal in inputs:
            x=torch.tensor([r+d['global_state'] for r in d['task_features']],dtype=torch.float32)
            mask=torch.tensor(d['task_mask'],dtype=torch.bool)
            for bits,m in models.items():
                e=torch.tensor(d['task_extra_features'],dtype=torch.float32,requires_grad=True)
                out=m.task_actor(x,e).flatten()
                derivative=torch.autograd.grad(out[mask].sum(),e)[0].flatten()[mask]
                rank=torch.distributions.Categorical(logits=out.detach()).logits.masked_fill(~mask,-1e9)
                chosen=int(rank.argmax())
                stats[bits].append({'episode':ep,'index':index,'selected':d['task_ids'][chosen],
                    'selected_work_minutes':d['task_work_minutes'][chosen],
                    'mean_logit_derivative_per_workday':float(derivative.mean()),
                    'positive_derivative_fraction':float((derivative>1e-8).float().mean()),
                    'legal_logit_range':float((out[mask].max()-out[mask].min()).detach())})
        out={}
        for bits,entries in stats.items():
            if not entries:raise ValueError('No eligible sensitivity states')
            out[bits]={'states':len(entries),**{k:mean(e[k] for e in entries) for k in ('selected_work_minutes','mean_logit_derivative_per_workday','positive_derivative_fraction','legal_logit_range')},
                       'selected_changed_from_00':sum(e['selected']!=ref['selected'] for e,ref in zip(entries,stats['00']))}
        if {b:fingerprint(m.state_dict()) for b,m in models.items()}!=frozen:raise RuntimeError('Sensitivity changed model')
        row={'seed':seed,'sampling':'Every25th existing stochastic decision, retain multiple eligible tasks with nonzero work range; endpoints fixed by original plan',
             'bits':['task_base','work_column'],'summary':out,'records':stats,'cache_sha256':source_hashes,'optimizer_steps':0,'new_rollouts':0}
        atomic_json(root/f'sensitivity_{seed}.json',row);rows.append({k:v for k,v in row.items() if k!='records'})
    atomic_json(root/'sensitivity_summary.json',{'post_hoc_diagnostic':True,'seeds':rows,'new_rollouts':0,'optimizer_steps':0,
        'limitations':'A partial score derivative is not causal TTC or reward. Uses existing training caches; no model selection.'})
    print(json.dumps({'seeds':[{k:v for k,v in r.items() if k not in ('cache_sha256','sampling')} for r in rows]},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');run(p.parse_args().root)
