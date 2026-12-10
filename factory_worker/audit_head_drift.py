"""Frozen task/worker crossovers and absence counterfactuals; no optimizer."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import argparse
import gzip
import json
from pathlib import Path
import shutil
import traceback

from .atomic_io import atomic_json
from .paired_common import digest,verify_registration,fingerprint
from .runner import torch_runtime
from .absence_audit import ObservedOrderEnv,interval_summary
from .order_environment import WAIT,audit_order_schedule
from .delivery_objective import score_deliveries
from .delivery_learning import delivery_return
from .diagnose_delivery import compare_original

COMBOS=[(0,0),(30,0),(0,30),(30,30)]


def compose_states(zero,last,task_step,worker_step):
    state={k:v for k,v in zero.items()}
    for prefix,step in [('task_actor.',task_step),('worker_actor.',worker_step)]:
        if step:state.update({k:v for k,v in last.items() if k.startswith(prefix)})
    return state  # critic stays atstep0; it does not choose deterministic actions


def same_state_scores(decision,models,version):
    import torch
    d=decision;g=torch.tensor(d.global_state);t=torch.tensor(d.task_features);c=torch.tensor(d.crew_features)
    out={}
    for step,model in models.items():
        full=model._distributions(g,t,None);td,cd=model._distributions(g,t,c,d.task_index,task_mask=d.task_mask)
        ti=int(full.logits.masked_fill(~torch.tensor(d.task_mask),-1e9).argmax())
        ci=int(cd.logits.argmax())
        out[str(step)]={'best_task':d.task_ids[ti],'best_crew':list(d.crew_ids[ci]),
                        'executed_task_logp':float(td.log_prob(torch.tensor(d.task_index))),
                        'executed_crew_logp':float(cd.log_prob(torch.tensor(d.crew_index))),
                        'task_entropy':float(td.entropy()),'crew_entropy':float(cd.entropy()),
                        'critic':float(model.critic(g).squeeze())}
    return out


def drive(case,model,version,score_models=None):
    import torch
    from .masked_delivery import sample_masked
    env=ObservedOrderEnv(case['instance'],case['orders'],observe=case['scenario']=='S2')
    trace=[];samples=[]
    with torch.inference_mode():
        while not env.done:
            env.advance()
            if env.done:break
            d=sample_masked(model,env,True,version)
            if not d.task_mask[d.task_index]:raise RuntimeError('Executed outside cached mask')
            if version=='guided_gate' and d.task_id==WAIT:raise RuntimeError('Guided voluntary WAIT')
            oid=d.task_id;entry={'step':len(trace),'time':env.t,'task':oid,'workers':list(d.worker_ids),
                               'legal_tasks':sum(d.task_mask),'crew_choices':len(d.crew_ids),
                               'task_logp':d.old_task_log_probability,'crew_logp':d.old_crew_log_probability,
                               'busy_workers':len(env.busy_workers)}
            if oid!=WAIT:
                op=env.operations[oid];entry.update(order=op['order_id'],family=op['family'],duration=env.processing_duration(oid,d.worker_ids))
            if score_models and len(trace)%25==0:
                samples.append({'step':len(trace),'time':env.t,'actual_task':oid,'order':entry.get('order'),
                                'predictions':same_state_scores(d,score_models,version),'cache':asdict(d)})
            if oid==WAIT:entry['explicit_wait_minutes']=env.wait()
            else:env.start(oid,d.worker_ids);entry['explicit_wait_minutes']=0.
            previous=env.t;env.advance();entry['automatic_advance_minutes']=env.t-previous;trace.append(entry)
            if len(trace)>50000:raise RuntimeError('Decision limit')
    resource=audit_order_schedule(env)
    if not resource['valid']:raise RuntimeError(resource['errors'])
    score=score_deliveries(case['orders'],env.receipts,env.t)
    result={'data_seed':case['data_seed'],'scenario':case['scenario'],'decisions':len(trace),'resource_valid':True,
            'delivery':score,'makespan_minutes':env.t,'return':delivery_return(score,env.horizon),
            'external_person_minutes':env.external_minutes,'availability':interval_summary(env),
            'schedule_sha256':sha256(json.dumps(env.records,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
    return result,trace,samples,env


def prepare(parent,root):
    parent=Path(parent).resolve();root=Path(root).resolve();protocol=verify_registration(parent,ready=True)
    if root.exists():raise ValueError('Use a new diagnostic directory')
    root.mkdir(parents=True);shutil.copytree(parent/'source'/'factory_worker',root/'source'/'factory_worker')
    for name in ('absence_audit.py','audit_head_drift.py'):
        shutil.copy2(Path(__file__).parent/name,root/'source'/'factory_worker'/name)
    atomic_json(root/'source_manifest.json',{p.name:digest(p) for p in sorted((root/'source'/'factory_worker').glob('*.py'))})
    models=[]
    for version in protocol['versions']:
        for seed in (631,632,630):
            directory=parent/'models'/version/f'seed_{seed}'
            paths={str(step):str(directory/('step0.pt' if step==0 else 'last.pt')) for step in (0,30)}
            models.append({'version':version,'rng_seed':seed,'paths':paths,'sha256':{k:digest(v) for k,v in paths.items()}})
    cases=[]
    for c in protocol['test_cases']:
        path=parent/'datasets'/'test'/f"case_{c['scenario']}_{c['data_seed']}.json"
        cases.append({**c,'path':str(path),'sha256':digest(path)})
    tasks=[]
    for spec in sorted(models,key=lambda x:(x['version']!='guided_gate',(631,632,630).index(x['rng_seed']))):
        chosen=cases if spec['version']=='guided_gate' else [c for c in cases if c['scenario']=='S2']
        for c in sorted(chosen,key=lambda x:(x['scenario']!='S2',x['data_seed'])):
            for t,w in COMBOS:tasks.append({'version':spec['version'],'rng_seed':spec['rng_seed'],'case':c['data_seed'],'task_step':t,'worker_step':w,'absence':'on'})
            if c['scenario']=='S2':
                for step in (0,30):tasks.append({'version':spec['version'],'rng_seed':spec['rng_seed'],'case':c['data_seed'],'task_step':step,'worker_step':step,'absence':'off'})
    credit=[]
    for seed in (630,631,632):
        path=parent/'models'/'guided_gate'/f'seed_{seed}'/'checkpoint_010.pt'
        row=parent/'models'/'guided_gate'/f'seed_{seed}'/'episode_011.json'
        case=parent/'datasets'/'train'/'case_S2_16010.json'
        credit.append({'rng_seed':seed,'checkpoint':str(path),'checkpoint_sha256':digest(path),
                       'expected_row':str(row),'expected_row_sha256':digest(row),'case':str(case),'case_sha256':digest(case)})
    plan={'parent':str(parent),'models':models,'cases':cases,'tasks':tasks,'logical_rollouts':len(tasks),'optimizer_steps':0,
          'head_combos':'T0W0, T30W0, T0W30, T30W30; critic fixed atstep0 for behavioral comparisons',
          'primary':'Candidate all8 cases; original S2 only; S2 calendar-off controls retain original due dates/materials/releases',
          'reproduction':'All original-calendar endpoints must reproduce stored test scores; no-absence controls are not fair industrial benchmark claims',
          'observations':'Unchanged event engine; nonexclusive N02 frontier blockers, exact feasible-crew witness not executed; same-state actor drift every25 decisions on S2 endpoints',
          'credit_replays':credit,'credit_scope':'Reconstruct existing guided episode11 from checkpoint10 and saved RNG; compute actual GAE and static first-minibatch gradients, never optimizer.step',
          'limitations':'Existing test cases reused for diagnosis; no new superiority claim or test-based checkpoint reselection'}
    if len(tasks)!=144:raise ValueError('Unexpected design size')
    atomic_json(root/'plan.json',plan);atomic_json(root/'status.json',{'phase':'prepared','completed':0,'total':144,'new_training_episodes':0})
    launch="import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent))\nsys.path.insert(1,"+repr(str(Path(protocol['project_root'])/'_pylib'))+")\nfrom factory_worker.audit_head_drift import main\nmain()\n"
    (root/'source'/'launch.py').write_text(launch,encoding='utf-8')
    print(json.dumps({'run_dir':str(root),'logical_rollouts':len(tasks),'new_training_episodes':0}))


def run(root):
    root=Path(root);plan=json.loads((root/'plan.json').read_text(encoding='utf-8'));torch=torch_runtime()
    from .policy import WorkerCooperativePolicy
    if (root/'complete.json').exists():raise ValueError('Already complete')
    results=root/'results';traces=root/'traces';results.mkdir(exist_ok=True);traces.mkdir(exist_ok=True)
    old=[json.loads(s) for s in (Path(plan['parent'])/'test.jsonl').read_text(encoding='utf-8').splitlines()]
    loaded={}
    for spec in plan['models']:
        states={};models={}
        for step,path in spec['paths'].items():
            if digest(path)!=spec['sha256'][step]:raise ValueError('Checkpoint changed')
            states[int(step)]=torch.load(path,map_location='cpu',weights_only=False)['state_dict']
            m=WorkerCooperativePolicy(20,12,22);m.load_state_dict(states[int(step)]);m.eval()
            for p in m.parameters():p.requires_grad_(False)
            models[int(step)]=m
        loaded[(spec['version'],spec['rng_seed'])]=(states,models)
    cases={}
    for c in plan['cases']:
        if digest(c['path'])!=c['sha256']:raise ValueError('Case changed')
        cases[c['data_seed']]=json.loads(Path(c['path']).read_text(encoding='utf-8'))
    try:
        for i,task in enumerate(plan['tasks']):
            v,s=task['version'],task['rng_seed'];t,w=task['task_step'],task['worker_step'];ds=task['case']
            uid=f"{v}_s{s}_d{ds}_T{t}W{w}_abs{task['absence']}";target=results/f'{uid}.json'
            atomic_json(root/'status.json',{'phase':'head_swap_rollout','completed':i,'total':144,'new_training_episodes':0,**task})
            if target.exists():continue
            states,score_models=loaded[(v,s)]
            model=WorkerCooperativePolicy(20,12,22);model.load_state_dict(compose_states(states[0],states[30],t,w));model.eval()
            for p in model.parameters():p.requires_grad_(False)
            before=fingerprint(model.state_dict());case=deepcopy(cases[ds])
            if task['absence']=='off':
                for worker in case['instance']['workers']:worker['unavailable']=[]
            observe_scores=score_models if case['scenario']=='S2' and task['absence']=='on' and t==w else None
            r,trace,samples,env=drive(case,model,v,observe_scores)
            r.update(task,evaluation_id=uid)
            if task['absence']=='on' and t==w:
                label='step0' if t==0 else 'last'
                ref=next(x for x in old if x['method']==v and x['rng_seed']==s and x.get('checkpoint_kind')==label and x['data_seed']==ds)
                compare_original(r,ref);r['endpoint_score_reproduced']=True
            if fingerprint(model.state_dict())!=before:raise RuntimeError('Frozen model changed')
            for name,rows in [('decisions',trace),('schedule',env.records),('availability',env.intervals),('same_state',samples)]:
                if not rows:continue
                with gzip.open(traces/f'{uid}_{name}.jsonl.gz','wt',encoding='utf-8') as f:
                    for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
            atomic_json(target,r)
            print(json.dumps({'completed':i+1,'seed':s,'version':v,'case':ds,'heads':[t,w],'absence':task['absence'],
                              'ttc':r['delivery']['weighted_tardiness_minutes'],'n02_finish':next(o['completion_minutes'] for o in r['delivery']['orders'] if o['id']=='N02')},ensure_ascii=False),flush=True)
        for spec in plan['models']:
            for k,p in spec['paths'].items():
                if digest(p)!=spec['sha256'][k]:raise RuntimeError('Formal model file changed')
        rows=[json.loads(p.read_text(encoding='utf-8')) for p in results.glob('*.json')]
        atomic_json(root/'complete.json',{'logical_rollouts':len(rows),'endpoint_replays':sum(r.get('endpoint_score_reproduced',False) for r in rows),
                    'all_resource_valid':all(r['resource_valid'] for r in rows),'formal_model_hashes_unchanged':True,'new_training_episodes':0,'optimizer_steps':0})
        atomic_json(root/'status.json',{'phase':'behavior_complete','completed':144,'total':144,'new_training_episodes':0})
    except Exception:
        (root/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');raise


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('prepare');q.add_argument('parent');q.add_argument('run_dir')
    q=sub.add_parser('run');q.add_argument('run_dir');a=p.parse_args()
    if a.command=='prepare':prepare(a.parent,a.run_dir)
    else:run(a.run_dir)


if __name__=='__main__':main()
