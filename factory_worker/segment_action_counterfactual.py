"""Single-task, matched-state counterfactuals inside informative segments.

Selection uses task identities/time only. Frozen source continuation and worker
head respond normally after exactly one forced task. No optimizer is called.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter,sleep
import traceback

from .atomic_io import atomic_json
from .paired_common import digest,fingerprint
from .runner import torch_runtime


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def read_gz(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return [json.loads(line) for line in f]


def gzwrite(path,rows):
    with gzip.open(path,'wt',encoding='utf-8',compresslevel=3) as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')


def head_for(cell,index):
    q=cell['segment'];inside=index>=q['start'] and (q['end'] is None or index<q['end'])
    return 1-cell['anchor'] if inside else cell['anchor']


def verify(root,selected=False):
    root=Path(root)
    if digest(root/'plan.json')!=(root/'plan.sha256').read_text().strip():raise ValueError('Plan changed')
    p=read(root/'plan.json')
    for path,want in p['protected_files'].items():
        if digest(path)!=want:raise ValueError('Protected input changed: '+path)
    for name,want in read(root/'source_manifest.json').items():
        if digest(root/'source'/'factory_worker'/name)!=want:raise ValueError('Source changed: '+name)
    if selected:
        if digest(root/'selection_lock.json')!=(root/'selection_lock.sha256').read_text().strip():raise ValueError('State selection changed')
        if read(root/'selection_lock.json')['plan_sha256']!=digest(root/'plan.json'):raise ValueError('Selection bound to another plan')
    return p


def prepare(previous,root):
    from .task_segment_switch import verify as previous_verify
    previous,root=Path(previous).resolve(),Path(root).resolve();old=previous_verify(previous)
    if read(previous/'complete.json')['segment_rollouts']!=192:raise ValueError('Previous segment experiment incomplete')
    if root.exists():raise ValueError('Use a new directory')
    root.mkdir(parents=True);shutil.copytree(previous/'source'/'factory_worker',root/'source'/'factory_worker')
    shutil.copy2(__file__,root/'source'/'factory_worker'/Path(__file__).name)
    protected=dict(old['protected_files']);cells=[]
    for w in old['windows']:
        for case in old['cases']:
            for anchor in (0,1):
                for q,order in ((2,'N02'),(4,'U01')):
                    uid=f"s{w['seed']}_d{case['data_seed']}_a{anchor}_q{q}"
                    paths={'result':previous/'results'/f'{uid}.json',
                           'signals':previous/'traces'/f'{uid}_signals.jsonl.gz',
                           'samples':previous/'traces'/f'{uid}_samples.jsonl.gz'}
                    cells.append({'id':uid,'seed':w['seed'],'data_seed':case['data_seed'],'scenario':case['scenario'],
                                  'case':case['path'],'anchor':anchor,'segment':next(s for s in old['segments'] if s['id']==q),
                                  'preferred_order':order,'files':{k:str(v) for k,v in paths.items()}})
                    protected.update({str(path):digest(path) for path in paths.values()})
    for name in ('plan.json','source_manifest.json','complete.json','completion_audit.json','analysis.json','next_step_decision.json','report_manifest.json'):
        path=previous/name;protected[str(path)]=digest(path)
    p={'title':'第2段实际分歧的单步收益与已提交更新方向；第4段U01保护','date':'2026-11-24',
       'previous':str(previous),'parent_training':old['parent_training'],'windows':old['windows'],'cases':old['cases'],'cells':cells,
       'worker':'Always the interval BEFORE worker head; recompute conditional crew for actual forced task',
       'selection_rule':'Per seed/case/anchor/segment, filter cached real old/new task disagreements. Prefer BOTH tasks in N02 forsegment2 or U01 forsegment4, otherwise any true disagreement. Choose lower temporal median. If cached disagreements absent, densely replay that exact source segment and apply same rule. If no dense disagreement either, retain missing cell, no substitution.',
       'selection_timing':'Lock all selected states before ANY counterfactual suffix result. No ranking by TTC/reward, logit size, advantage or outcome.',
       'planned_cells':96,'branches_per_state':2,'max_suffix_rollouts':192,
       'continuation':'Replay original source segment policy prefix; force exactly1old/new task; resume same frozen source piecewise task-head controller. Policy responds normally, do not replay stale actions.',
       'snapshot':'Deepcopy the fully reconstructed environment. Original source choice must reproduce full schedule hash, delivery and reward; snapshot must stay unchanged across clones.',
       'update_direction':'Exact after-minus-before change in new-task versus old-task log probability on same inputs; also first-order gradient dot committed task-parameter displacement, split base/work-column. Descriptive completed-interval direction, not a new PPO step.',
       'advantage':'Both frozen critics, original gamma1/lambda.95 full-trajectory GAE and normalization, exact suffix MC advantage. Diagnostic rollouts, not actual stochastic PPO training caches.',
       'return_tolerance':1e-6,'preference_tolerance':1e-6,'new_training_episodes':0,'optimizer_steps':0,
       'limitations':'Reused8validation cases/4profiles and3warm-start intervals. Median fixed-stride state per source path; dense fallback is input-only replay. Finite deterministic continuation return is not expected action value. No policy selection, repair or independent superiority claim.',
       'protected_files':protected}
    atomic_json(root/'plan.json',p);(root/'plan.sha256').write_text(digest(root/'plan.json'),encoding='utf-8')
    atomic_json(root/'source_manifest.json',{f.name:digest(f) for f in sorted((root/'source'/'factory_worker').glob('*.py'))})
    project=Path(old['parent_training']).parents[1]
    launch=('import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent))\nsys.path.insert(1,'+
            repr(str(project/'_pylib'))+')\nfrom factory_worker.segment_action_counterfactual import main\nif __name__=="__main__":main()\n')
    (root/'source'/'launch.py').write_text(launch,encoding='utf-8')
    for directory in ('results','traces','states','worker_status','selection_audits'):(root/directory).mkdir()
    atomic_json(root/'status.json',{'phase':'prepared','cells':96,'max_suffix_rollouts':192,'new_training_episodes':0,'optimizer_steps':0})
    print(json.dumps({'root':str(root),'cells':96,'max_suffix_rollouts':192}))


def choose(candidates,order):
    different=[r for r in candidates if r['policies']['0']['task']!=r['policies']['1']['task']]
    preferred=[r for r in different if all(r['policies'][k]['task'].startswith(order+'/') for k in ('0','1'))]
    pool=sorted(preferred or different,key=lambda r:r['index'])
    return (pool[(len(pool)-1)//2] if pool else None),len(different),len(preferred)


def dense_scan(cell,policies):
    from .order_environment import OrderDeliveryEnv
    from .task_work_cache import sample_task_work
    from .task_first_divergence import execute
    from .task_segment_switch import same_state
    case=read(cell['case']);env=OrderDeliveryEnv(case['instance'],case['orders']);refs=read_gz(cell['files']['signals']);found=[]
    for i,ref in enumerate(refs):
        if cell['segment']['end'] is not None and i>=cell['segment']['end']:break
        env.advance();head=head_for(cell,i);d=sample_task_work(policies[head],env,True)
        if (env.t,d.task_id,list(d.worker_ids))!=(ref['time'],ref['task'],ref['workers']):raise RuntimeError('Dense source replay differs')
        if i>=cell['segment']['start'] and sum(d.task_mask)>1:
            ranks=same_state(d,policies)
            if ranks['0']['task']!=ranks['1']['task']:
                found.append({'index':i,'time':env.t,'head':head,'decision':asdict(d),'policies':ranks})
        execute(env,d)
    return found


def select(root):
    from .task_segment_switch import load_models,model_hash
    root=Path(root);p=verify(root);torch_runtime()
    if list((root/'results').glob('*.json')):raise ValueError('Selection must precede suffix outcomes')
    selected=[];missing=[];loaded={}
    for cell in p['cells']:
        sample,n,npreferred=choose(read_gz(cell['files']['samples']),cell['preferred_order']);mode='fixed_stride_cache'
        if sample is None:
            if cell['seed'] not in loaded:loaded[cell['seed']]=load_models(p,cell['seed'])
            original,opts,policies,stable=loaded[cell['seed']]
            candidates=dense_scan(cell,policies);sample,n,npreferred=choose(candidates,cell['preferred_order']);mode='dense_input_only_replay'
            if model_hash(original,opts,policies)!=stable:raise RuntimeError('Dense scan mutated model')
            gzwrite(root/'selection_audits'/f"{cell['id']}_dense_disagreements.jsonl.gz",candidates)
        if sample is None:
            missing.append({'cell':cell['id'],'reason':'No real task disagreement inside registered source segment'});continue
        state={**cell,'index':sample['index'],'time':sample['time'],'old_task':sample['policies']['0']['task'],
               'new_task':sample['policies']['1']['task'],'source_choice':1-cell['anchor'],
               'selection_mode':mode,'eligible_disagreements':n,'preferred_disagreements':npreferred,
               'preferred_order_selected':all(sample['policies'][k]['task'].startswith(cell['preferred_order']+'/') for k in ('0','1')),
               'cached_decision':sample['decision']}
        state=json.loads(json.dumps(state));atomic_json(root/'states'/f"{cell['id']}.json",state);selected.append(state)
    lock={'plan_sha256':digest(root/'plan.json'),'states':selected,'missing':missing,'selected_states':len(selected),
          'suffix_rollouts':2*len(selected),'counterfactual_results_before_lock':0,'new_training_episodes':0}
    atomic_json(root/'selection_lock.json',lock);(root/'selection_lock.sha256').write_text(digest(root/'selection_lock.json'),encoding='utf-8')
    verify(root,True);print(json.dumps({'selected':len(selected),'missing':len(missing),'dense_selected':sum(s['selection_mode'].startswith('dense') for s in selected),'preferred':sum(s['preferred_order_selected'] for s in selected),'rollouts':2*len(selected)}),flush=True)


def reconstruct(state,policies):
    from .order_environment import OrderDeliveryEnv
    from .task_work_cache import sample_task_work
    from .task_first_divergence import execute,scheduling_state_hash
    case=read(state['case']);refs=read_gz(state['files']['signals']);env=OrderDeliveryEnv(case['instance'],case['orders'])
    for i in range(state['index']):
        env.advance();d=sample_task_work(policies[head_for(state,i)],env,True);r=refs[i]
        if (env.t,d.task_id,list(d.worker_ids))!=(r['time'],r['task'],r['workers']):raise RuntimeError('Source prefix differs')
        execute(env,d)
    env.advance();d=sample_task_work(policies[head_for(state,state['index'])],env,True)
    if (env.t,d.task_id,list(d.worker_ids))!=(refs[state['index']]['time'],refs[state['index']]['task'],refs[state['index']]['workers']):raise RuntimeError('Entry differs')
    if json.loads(json.dumps(asdict(d)))!=state['cached_decision']:raise RuntimeError('Frozen state inputs differ from locked cache')
    return env,refs,scheduling_state_hash(env)


def update_direction(state,policies,original):
    import torch
    from .task_first_divergence import preference
    d=state['cached_decision'];view={'before_decision':d,'old_task':state['old_task'],'new_task':state['new_task']}
    out=preference(view,original[0],original[1])
    g=torch.tensor(d['global_state']);t=torch.tensor(d['task_features']);e=torch.tensor(d['task_extra_features'])
    old=d['task_ids'].index(state['old_task']);new=d['task_ids'].index(state['new_task'])
    with torch.enable_grad():
        td=policies[0]._distributions(g,t,None,task_mask=d['task_mask'],task_extra=e)
        contrast=td.logits[new]-td.logits[old];named=list(policies[0].task_actor.named_parameters())
        gs=torch.autograd.grad(contrast,[v for _,v in named],allow_unused=True)
    after=dict(policies[1].task_actor.named_parameters());parts={'task_base':0.,'work_column':0.}
    for (name,param),grad in zip(named,gs):
        if grad is None:continue
        role='work_column' if name=='work_weight' else 'task_base'
        parts[role]+=float((grad.detach()*(after[name].detach()-param.detach())).sum())
    out['first_order_committed_displacement']=parts
    out['first_order_total']=sum(parts.values());out['optimizer_steps']=0
    return out


def suffix(state,choice,snapshot,refs,original,policies):
    import torch
    from .task_first_divergence import forced_decision,execute,potential,scheduling_state_hash
    from .task_work_cache import sample_task_work
    from .task_work_update import advantages_and_targets
    from .order_environment import audit_order_schedule
    env=deepcopy(snapshot)
    if scheduling_state_hash(env)!=scheduling_state_hash(snapshot):raise RuntimeError('Environment deepcopy changes entry state')
    start=state['index'];case=read(state['case']);rewards=[r['reward'] for r in refs[:start]]
    values=[[r['critics'][str(k)]['value'] for r in refs[:start]] for k in (0,1)]
    trace=[{k:r[k] for k in ('index','time','task','workers')} for r in refs[:start]];previous=sum(rewards);prefix_return=previous;forced=None
    with torch.no_grad():
        while not env.done:
            env.advance()
            if env.done:break
            i=len(trace);head=head_for(state,i)
            if i==start:
                d=forced_decision(policies[head],env,state['old_task'] if choice==0 else state['new_task']);forced=asdict(d)
                lp,_,_=policies[head].evaluate(d);error=abs(float(lp)-d.old_log_probability)
                if error>3e-6:raise RuntimeError('Forced joint probability replay differs')
            else:d=sample_task_work(policies[head],env,True)
            values[0].append(d.old_value);values[1].append(float(original[1].critic(torch.tensor(d.global_state)).squeeze()))
            trace.append({'index':i,'time':env.t,'task':d.task_id,'workers':list(d.worker_ids)})
            execute(env,d);current,score=potential(env,case);rewards.append(current-previous);previous=current
            if len(trace)>50000:raise RuntimeError('Decision limit')
    resource=audit_order_schedule(env)
    if not resource['valid']:raise RuntimeError(resource['errors'])
    final,score=potential(env,case)
    if not score['all_registered_orders_complete'] or len(trace)!=len(refs):raise RuntimeError('Incomplete or changed dispatch coverage')
    if abs(sum(rewards)-final)>1e-6:raise RuntimeError('Reward telescoping mismatch')
    arrays={};signals={}
    for k in (0,1):
        vs=torch.tensor(values[k],dtype=torch.float32);normalized,targets=advantages_and_targets({'old_value':vs},rewards)
        raw=targets-vs;mc=torch.tensor(rewards,dtype=torch.float32).flip(0).cumsum(0).flip(0)
        arrays[str(k)]={'value':vs,'raw':raw,'normalized':normalized,'mc_advantage':mc-vs}
        signals[str(k)]={'state_value':values[k][start],'suffix_MC_return':final-prefix_return,
                         'MC_advantage':final-prefix_return-values[k][start],
                         'raw_GAE':float(raw[start]),'normalized_GAE':float(normalized[start])}
    result={'cell':state['id'],'seed':state['seed'],'data_seed':state['data_seed'],'scenario':state['scenario'],
            'anchor':state['anchor'],'segment':state['segment']['id'],'state_index':start,'time':state['time'],
            'choice':choice,'forced_task':forced['task_id'],'forced_workers':forced['worker_ids'],'decisions':len(trace),
            'delivery':score,'return':final,'makespan_minutes':env.t,'external_person_minutes':env.external_minutes,
            'schedule_sha256':fingerprint(env.records),'resource_valid':True,'forced_probability_replay_error':error,
            'prefix_return':prefix_return,'entry_signals':signals,'optimizer_steps':0,'new_training_episodes':0}
    if choice==state['source_choice']:
        from .diagnose_delivery import compare_original
        source=read(state['files']['result']);compare_original(result,source)
        if result['schedule_sha256']!=source['schedule_sha256']:raise RuntimeError('Original source branch does not reproduce full schedule')
        result['source_schedule_hash_reproduced']=True
    signal_rows=({'index':i,**d,'reward':rewards[i],'critics':{key:{n:float(v[i]) for n,v in data.items()} for key,data in arrays.items()}} for i,d in enumerate(trace))
    return result,signal_rows,env.records,forced


def run_seed(root,seed,preflight=False):
    from .task_segment_switch import load_models,model_hash
    from .task_first_divergence import scheduling_state_hash
    root=Path(root);p=verify(root,True);torch_runtime();selection=read(root/'selection_lock.json')
    if not preflight:
        ready=read(root/'ready.json')
        if not ready['passed'] or ready['selection_lock_sha256']!=digest(root/'selection_lock.json'):raise ValueError('Preflight not bound to selection')
    original,opts,policies,stable=load_models(p,seed)
    states=[s for s in selection['states'] if s['seed']==seed]
    if preflight:
        states=[next(s for s in states if s['segment']['id']==q and s['anchor']==anchor) for q,anchor in ((2,0),(4,1))]
    try:
        for state in states:
            entry=root/'states'/f"{state['id']}_direction.json"
            if all((root/'results'/f"{state['id']}_c{c}.json").exists() for c in (0,1)) and entry.exists():continue
            atomic_json(root/'worker_status'/f'{seed}.json',{'phase':'reconstruct_source_state','cell':state['id'],'index':state['index']})
            snapshot,refs,entry_hash=reconstruct(state,policies);direction=update_direction(state,policies,original)
            atomic_json(entry,{**direction,'cell':state['id'],'entry_state_sha256':entry_hash})
            for choice in (0,1):
                uid=f"{state['id']}_c{choice}";target=root/'results'/f'{uid}.json'
                if target.exists():continue
                atomic_json(root/'worker_status'/f'{seed}.json',{'phase':'single_task_suffix','cell':state['id'],'index':state['index'],'choice':choice})
                t0=perf_counter();r,signals,schedule,forced=suffix(state,choice,snapshot,refs,original,policies)
                r['elapsed_seconds']=perf_counter()-t0;gzwrite(root/'traces'/f'{uid}_signals.jsonl.gz',signals)
                gzwrite(root/'traces'/f'{uid}_schedule.jsonl.gz',schedule);atomic_json(root/'traces'/f'{uid}_forced_cache.json',forced);atomic_json(target,r)
                if scheduling_state_hash(snapshot)!=entry_hash:raise RuntimeError('Suffix altered common snapshot')
            print(json.dumps({'seed':seed,'cell_complete':state['id'],'index':state['index']}),flush=True)
        if model_hash(original,opts,policies)!=stable:raise RuntimeError('Direction/suffix audit mutated weights or Adam')
        verify(root,True);atomic_json(root/'worker_status'/f'{seed}.json',{'phase':'preflight_complete' if preflight else 'complete','models_and_optimizers_unchanged':True,'new_training_episodes':0,'optimizer_steps':0})
    except Exception:
        (root/f'failure_{seed}.txt').write_text(traceback.format_exc(),encoding='utf-8');raise


def preflight(root):
    root=Path(root);p=verify(root,True)
    for w in p['windows']:run_seed(root,w['seed'],True)
    rows=[read(f) for f in (root/'results').glob('*.json')]
    if len(rows)!=12 or sum(r.get('source_schedule_hash_reproduced',False) for r in rows)!=6:raise RuntimeError('Preflight control coverage mismatch')
    atomic_json(root/'ready.json',{'passed':True,'registered_suffix_results':12,'source_schedule_hash_reproductions':6,
                'selection_lock_sha256':digest(root/'selection_lock.json'),'source_manifest_sha256':digest(root/'source_manifest.json'),
                'snapshot_copy_control_passed':True,'models_and_optimizers_unchanged':True,'optimizer_steps':0})
    print(json.dumps(read(root/'ready.json')),flush=True)


def finalize(root):
    root=Path(root);p=verify(root,True);lock=read(root/'selection_lock.json');rows=[read(f) for f in (root/'results').glob('*.json')]
    expected={(s['id'],c) for s in lock['states'] for c in (0,1)}
    if len(rows)!=len(expected) or {(r['cell'],r['choice']) for r in rows}!=expected:raise RuntimeError('Suffix coverage incomplete')
    for w in p['windows']:
        status=read(root/'worker_status'/f"{w['seed']}.json")
        if status['phase']!='complete' or not status['models_and_optimizers_unchanged']:raise RuntimeError('Frozen worker completion missing')
    receipt={'states':lock['selected_states'],'missing_cells':len(lock['missing']),'suffix_rollouts':len(rows),
             'source_schedule_hash_reproductions':sum(r.get('source_schedule_hash_reproduced',False) for r in rows),
             'all_resources_valid':all(r['resource_valid'] for r in rows),
             'max_forced_probability_replay_error':max(r['forced_probability_replay_error'] for r in rows),
             'models_and_optimizers_unchanged':True,'protected_files_unchanged':True,'new_training_episodes':0,'optimizer_steps':0}
    atomic_json(root/'complete.json',receipt);atomic_json(root/'status.json',{'phase':'complete',**receipt});print(json.dumps(receipt),flush=True)


def run(root):
    root=Path(root).resolve();p=verify(root,True)
    if not read(root/'ready.json')['passed']:raise ValueError('Preflight missing')
    jobs=[]
    for w in p['windows']:
        seed=w['seed'];out=open(root/f'worker_{seed}.log','a',encoding='utf-8');err=open(root/f'worker_{seed}.err','a',encoding='utf-8')
        proc=subprocess.Popen([sys.executable,'-X','utf8',str(root/'source'/'launch.py'),'seed',str(root),'--seed',str(seed)],stdout=out,stderr=err);jobs.append((proc,out,err))
    while any(proc.poll() is None for proc,_,_ in jobs):
        atomic_json(root/'status.json',{'phase':'single_task_counterfactual','completed':len(list((root/'results').glob('*.json'))),
                    'total':read(root/'selection_lock.json')['suffix_rollouts'],'new_training_episodes':0,'optimizer_steps':0});sleep(3)
    for proc,out,err in jobs:
        out.close();err.close()
        if proc.returncode:raise RuntimeError('Counterfactual worker failed; inspect retained logs')
    finalize(root)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','select','preflight','run','seed','finalize']);p.add_argument('root');p.add_argument('--previous');p.add_argument('--seed',type=int);a=p.parse_args()
    if a.command=='prepare':prepare(a.previous,a.root)
    elif a.command=='select':select(a.root)
    elif a.command=='preflight':preflight(a.root)
    elif a.command=='seed':run_seed(a.root,a.seed)
    elif a.command=='finalize':finalize(a.root)
    else:run(a.root)


if __name__=='__main__':main()
