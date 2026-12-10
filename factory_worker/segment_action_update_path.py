"""Read the five already-committed updates at every locked diagnostic state."""
import argparse
import json
from pathlib import Path

from .atomic_io import atomic_json
from .paired_common import digest
from .runner import torch_runtime


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def run(root):
    root=Path(root).resolve();p=read(root/'plan.json');lock=read(root/'selection_lock.json');torch=torch_runtime()
    from .train_task_work_paired import load_model
    from .task_first_divergence import cp
    paths=[];records=[]
    for w in p['windows']:
        models=[]
        for ep in range(w['before'],w['after']+1):
            path=cp(p['parent_training'],w['seed'],ep);want=p['protected_files'][str(path)]
            if digest(path)!=want:raise ValueError('Committed checkpoint changed')
            m,_=load_model(torch.load(path,map_location='cpu',weights_only=False),'task_work');m.eval();models.append((ep,m))
            paths.append({'seed':w['seed'],'episode':ep,'path':str(path),'sha256':want})
        for s in lock['states']:
            if s['seed']!=w['seed']:continue
            d=s['cached_decision'];g=torch.tensor(d['global_state']);t=torch.tensor(d['task_features']);e=torch.tensor(d['task_extra_features'])
            mask=torch.tensor(d['task_mask'],dtype=torch.bool);oi=d['task_ids'].index(s['old_task']);ni=d['task_ids'].index(s['new_task']);points=[]
            with torch.no_grad():
                for ep,m in models:
                    td=m._distributions(g,t,None,task_mask=d['task_mask'],task_extra=e)
                    full=m._distributions(g,t,None,task_extra=e).logits.masked_fill(~mask,-1e9)
                    points.append({'episode':ep,'best_task':d['task_ids'][int(full.argmax())],
                                   'new_minus_old_logp':float(td.logits[ni]-td.logits[oi])})
            direction=read(root/'states'/f"{s['id']}_direction.json") if (root/'states'/f"{s['id']}_direction.json").exists() else None
            gain=points[-1]['new_minus_old_logp']-points[0]['new_minus_old_logp']
            if direction and abs(gain-direction['relative_new_task_logp_gain'])>1e-6:raise ValueError('Endpoint preference gain differs')
            deltas=[b['new_minus_old_logp']-a['new_minus_old_logp'] for a,b in zip(points,points[1:])]
            positive=sum(d>p['preference_tolerance'] for d in deltas);negative=sum(d < -p['preference_tolerance'] for d in deltas)
            records.append({'cell':s['id'],'seed':s['seed'],'segment':s['segment']['id'],'anchor':s['anchor'],'points':points,
                            'adjacent_contrast_deltas':deltas,'endpoint_gain':gain,'nonmonotonic_contrast':bool(positive and negative),
                            'top_task_changes':sum(a['best_task']!=b['best_task'] for a,b in zip(points,points[1:]))})
    for spec in paths:
        if digest(spec['path'])!=spec['sha256']:raise ValueError('Read-only path audit changed checkpoint')
    result={'posthoc_fixed_state_score_audit':True,'checkpoints':paths,'records':records,
            'summary':{str(q):{'states':sum(r['segment']==q for r in records),
                             'nonmonotonic_paired_preference_states':sum(r['segment']==q and r['nonmonotonic_contrast'] for r in records),
                             'adjacent_argmax_changes':sum(r['top_task_changes'] for r in records if r['segment']==q)} for q in (2,4)},
            'optimizer_steps':0,'new_training_episodes':0,
            'limitations':'Score all6existing checkpoints on locked states; source continuation is held fixed in the branch experiment. This is not a replay of intermediate-policy outcomes or minibatch gradients.'}
    atomic_json(root/'committed_update_paths.json',result)
    print(json.dumps({'checkpoints':len(paths),'states':len(records),'summary':result['summary']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');run(p.parse_args().root)
