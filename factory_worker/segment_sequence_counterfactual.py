"""2/4/8 task-controller choices on locked segment2 states; no training.

The arm matching the source head is identical for all three short horizons.
Run its native control once per state, and retain explicit logical references.
"""
import argparse
from copy import deepcopy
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

HORIZONS=[2,4,8]


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def read_gz(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return [json.loads(line) for line in f]


def gzwrite(path,rows):
    with gzip.open(path,'wt',encoding='utf-8',compresslevel=3) as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')


def verify(root):
    root=Path(root)
    if digest(root/'plan.json')!=(root/'plan.sha256').read_text().strip():raise ValueError('Sequence plan changed')
    p=read(root/'plan.json')
    for path,want in p['protected_files'].items():
        if digest(path)!=want:raise ValueError('Protected input changed: '+path)
    for name,want in read(root/'source_manifest.json').items():
        if digest(root/'source'/'factory_worker'/name)!=want:raise ValueError('Frozen source changed: '+name)
    return p


def prepare(previous,root):
    from .segment_action_counterfactual import verify as previous_verify
    previous,root=Path(previous).resolve(),Path(root).resolve();old=previous_verify(previous,True)
    if read(previous/'complete.json')['source_schedule_hash_reproductions']!=96:raise ValueError('Previous one-step audit incomplete')
    if root.exists():raise ValueError('Use a new directory')
    locked=read(previous/'selection_lock.json');states=[s for s in locked['states'] if s['segment']['id']==2]
    if len(states)!=48:raise ValueError('Expected all48previously locked primary states')
    if any(s['index']+8>s['segment']['end'] for s in states):raise ValueError('A sequence crosses the registered segment; do not silently truncate')
    root.mkdir(parents=True);shutil.copytree(previous/'source'/'factory_worker',root/'source'/'factory_worker')
    shutil.copy2(__file__,root/'source'/'factory_worker'/Path(__file__).name)
    protected=dict(old['protected_files'])
    for name in ('plan.json','source_manifest.json','selection_lock.json','selection_lock.sha256','complete.json','completion_audit.json','analysis.json','next_step_decision.json','report_manifest.json'):
        path=previous/name;protected[str(path)]=digest(path)
    for s in locked['states']:
        for c in (0,1):
            path=previous/'results'/f"{s['id']}_c{c}.json";protected[str(path)]=digest(path)
        if s['segment']['id']==2:
            path=previous/'states'/f"{s['id']}_direction.json";protected[str(path)]=digest(path)
    p={'title':'第2段锁定状态的2/4/8步连续选择反事实','date':'2026-11-25','previous':str(previous),
       'parent_training':old['parent_training'],'windows':old['windows'],'cases':old['cases'],'states':states,'horizons':HORIZONS,
       'selection':'Reuse ALL48locked segment2states exactly, no relocation, no outcome selection or new cases',
       'worker':'Always the interval BEFORE worker head, freshly conditioned on the task actually selected',
       'intervention':'For exactlyLdispatches from the common snapshot use BEFORE or AFTER task head, responding to each new state; then resume the SAME frozen source piecewise controller. No forced stale task sequence.',
       'boundaries':'All selected indices425..725 plus8 remain below800; every horizon really has2/4/8dispatches. Physical clock elapsed is reported independently.',
       'native_control_reuse':'The source head is constant throughout all8possible intervention dispatches. Run that identical native arm once/state, compare its full original schedule hash, and reuse it for all3lengths. Alternate arms are independently simulated.',
       'states_count':48,'paired_sequence_comparisons':144,'logical_arm_results':288,
       'native_physical_controls':48,'alternate_physical_suffixes':144,'main_physical_suffixes':192,
       'extra_L1_technical_suffixes':3,'total_physical_suffixes':195,
       'preflight':'First locked anchor0state for each seed: rerun native plus alternate L1, reproduce BOTH previous one-step schedules and returns; native controls count inside main192. Three alternate L1 are technical checks only.',
       'U01_protection':'Reuse and hash-protect all48previous segment4U01 pairs; do not claim new multi-step U01 test. Also report U01 and N01 consequences of EACH segment2sequence.',
       'outputs':'N02completion time and tardiness, totalTTC, late-order count, per-order consequences and cumulative delivery reward; finite return contrasts versus both frozen GAE estimates at the same entry',
       'direction':'Sum after-minus-before log probabilities of executed task choices over the controlled Lstates. Difference between arms is a finite sequence preference contrast, not actual PPO minibatch credit.',
       'gamma':1.,'GAE_lambda':.95,'tolerance':1e-6,'new_training_episodes':0,'optimizer_steps':0,
       'limitations':'Reused8validation cases/4profiles,3warm-start intervals,2source paths per case. Length effects interact with source continuation and are not independent policy benchmarks. Nonurgent early completion need not improve the unchanged reward. No training repair or superiority claim.',
       'protected_files':protected}
    atomic_json(root/'plan.json',p);(root/'plan.sha256').write_text(digest(root/'plan.json'),encoding='utf-8')
    atomic_json(root/'source_manifest.json',{f.name:digest(f) for f in sorted((root/'source'/'factory_worker').glob('*.py'))})
    project=Path(old['parent_training']).parents[1]
    launch=('import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent))\nsys.path.insert(1,'+
            repr(str(project/'_pylib'))+')\nfrom factory_worker.segment_sequence_counterfactual import main\nif __name__=="__main__":main()\n')
    (root/'source'/'launch.py').write_text(launch,encoding='utf-8')
    for d in ('results','traces','worker_status','preflight'):(root/d).mkdir()
    atomic_json(root/'status.json',{'phase':'prepared','main_physical_suffixes':192,'extra_L1_technical_suffixes':3,'logical_arm_results':288,'new_training_episodes':0})
    print(json.dumps({'root':str(root),'states':48,'lengths':HORIZONS,'comparisons':144,'main_physical_suffixes':192,'extra_technical_suffixes':3}))


def likelihood_change(d,policies):
    import torch
    g=torch.tensor(d.global_state);t=torch.tensor(d.task_features);e=torch.tensor(d.task_extra_features);logs=[]
    with torch.no_grad():
        for m in policies:
            td=m._distributions(g,t,None,task_mask=d.task_mask,task_extra=e)
            logs.append(float(td.log_prob(torch.tensor(d.task_index))))
    return logs[1]-logs[0]


def rollout(state,choice,horizon,snapshot,refs,original,policies):
    import torch
    from .segment_action_counterfactual import head_for
    from .task_first_divergence import execute,potential,scheduling_state_hash
    from .task_work_cache import sample_task_work
    from .task_work_update import advantages_and_targets
    from .order_environment import audit_order_schedule
    env=deepcopy(snapshot);start=state['index'];case=read(state['case'])
    if scheduling_state_hash(env)!=scheduling_state_hash(snapshot):raise RuntimeError('Snapshot copy differs')
    rewards=[r['reward'] for r in refs[:start]];values=[[r['critics'][str(k)]['value'] for r in refs[:start]] for k in (0,1)]
    trace=[{k:r[k] for k in ('index','time','task','workers')} for r in refs[:start]];previous=sum(rewards);prefix_return=previous
    task_logp_changes=[];controlled=[];max_error=0.;end_time=None
    with torch.no_grad():
        while not env.done:
            env.advance()
            if env.done:break
            i=len(trace);inside=choice is not None and start<=i<start+horizon
            head=choice if inside else head_for(state,i);d=sample_task_work(policies[head],env,True)
            # Native master stores its first8logpchanges for reuse at each L.
            if start<=i<start+(8 if choice is None else horizon):
                lp,_,_=policies[head].evaluate(d);err=abs(float(lp)-d.old_log_probability);max_error=max(max_error,err)
                if err>3e-6:raise RuntimeError('Sequence probability replay differs')
                task_logp_changes.append(likelihood_change(d,policies))
                controlled.append({'index':i,'time':env.t,'task':d.task_id,'workers':list(d.worker_ids),'head':head})
            if choice is not None and i==start+horizon:end_time=env.t
            values[0].append(d.old_value);values[1].append(float(original[1].critic(torch.tensor(d.global_state)).squeeze()))
            trace.append({'index':i,'time':env.t,'task':d.task_id,'workers':list(d.worker_ids)})
            execute(env,d);current,score=potential(env,case);rewards.append(current-previous);previous=current
            if len(trace)>50000:raise RuntimeError('Dispatch limit')
    audit=audit_order_schedule(env)
    if not audit['valid']:raise RuntimeError(audit['errors'])
    final,score=potential(env,case)
    if not score['all_registered_orders_complete'] or len(trace)!=len(refs):raise RuntimeError('Incomplete or changed dispatch count')
    if abs(sum(rewards)-final)>1e-6:raise RuntimeError('Reward telescoping failed')
    if len(controlled)!=(8 if choice is None else horizon):raise RuntimeError('Sequence length was silently changed')
    arrays={};signals={}
    for k in (0,1):
        vs=torch.tensor(values[k],dtype=torch.float32);normal,target=advantages_and_targets({'old_value':vs},rewards);raw=target-vs
        mc=torch.tensor(rewards,dtype=torch.float32).flip(0).cumsum(0).flip(0)
        arrays[str(k)]={'value':vs,'raw':raw,'normalized':normal,'mc_advantage':mc-vs}
        signals[str(k)]={'state_value':values[k][start],'MC_advantage':final-prefix_return-values[k][start],
                         'suffix_MC_return':final-prefix_return,'raw_GAE':float(raw[start]),'normalized_GAE':float(normal[start])}
    r={'cell':state['id'],'seed':state['seed'],'data_seed':state['data_seed'],'scenario':state['scenario'],'anchor':state['anchor'],
       'state_index':start,'time':state['time'],'choice':choice,'horizon':horizon,'decisions':len(trace),'delivery':score,
       'return':final,'makespan_minutes':env.t,'external_person_minutes':env.external_minutes,'schedule_sha256':fingerprint(env.records),
       'entry_signals':signals,'prefix_return':prefix_return,'task_logp_changes':task_logp_changes,'controlled_actions':controlled,
       'sequence_end_time':end_time,'max_sequence_probability_replay_error':max_error,'resource_valid':True,'new_training_episodes':0,'optimizer_steps':0}
    if choice is None:
        from .diagnose_delivery import compare_original
        source=read(state['files']['result']);compare_original(r,source)
        if r['schedule_sha256']!=source['schedule_sha256']:raise RuntimeError('Native source schedule not reproduced')
        r['source_schedule_hash_reproduced']=True
    signal_rows=({'index':i,**d,'reward':rewards[i],'critics':{key:{name:float(v[i]) for name,v in data.items()} for key,data in arrays.items()}} for i,d in enumerate(trace))
    return r,signal_rows,env.records


def save_rollout(root,uid,state,choice,horizon,snapshot,refs,original,policies,technical=False):
    folder=root/'preflight' if technical else root/'results';target=folder/f'{uid}.json'
    if target.exists():return read(target)
    t0=perf_counter();r,signals,records=rollout(state,choice,horizon,snapshot,refs,original,policies);r['elapsed_seconds']=perf_counter()-t0
    gzwrite(root/'traces'/f'{uid}_signals.jsonl.gz',signals);gzwrite(root/'traces'/f'{uid}_schedule.jsonl.gz',records);atomic_json(target,r)
    return r


def preflight(root):
    from .task_segment_switch import load_models,model_hash
    from .segment_action_counterfactual import reconstruct
    from .diagnose_delivery import compare_original
    root=Path(root);p=verify(root);torch_runtime();checks=[]
    for w in p['windows']:
        original,opts,policies,stable=load_models(p,w['seed']);state=next(s for s in p['states'] if s['seed']==w['seed'] and s['anchor']==0)
        snapshot,refs,state_hash=reconstruct(state,policies)
        native=save_rollout(root,state['id']+'_native',state,None,0,snapshot,refs,original,policies)
        alternate=save_rollout(root,state['id']+'_technical_L1',state,1-state['source_choice'],1,snapshot,refs,original,policies,True)
        for c,r in ((state['source_choice'],native),(1-state['source_choice'],alternate)):
            source=read(Path(p['previous'])/'results'/f"{state['id']}_c{c}.json");compare_original(r,source)
            if r['schedule_sha256']!=source['schedule_sha256']:raise RuntimeError('L1executor does not reproduce previous single-action branch')
        from .task_first_divergence import scheduling_state_hash
        if scheduling_state_hash(snapshot)!=state_hash or model_hash(original,opts,policies)!=stable:raise RuntimeError('Preflight changed snapshot/weights/Adam')
        checks.append({'seed':w['seed'],'state':state['id'],'native_and_alternate_L1_schedules_reproduced':True})
    verify(root);atomic_json(root/'ready.json',{'passed':True,'checks':checks,'previous_L1_schedule_reproductions':6,
                'native_controls_inside_main_budget':3,'extra_alternate_L1_checks':3,'plan_sha256':digest(root/'plan.json'),
                'source_manifest_sha256':digest(root/'source_manifest.json'),'new_training_episodes':0,'optimizer_steps':0})
    print(json.dumps(read(root/'ready.json')),flush=True)


def run_seed(root,seed):
    from .task_segment_switch import load_models,model_hash
    from .segment_action_counterfactual import reconstruct
    from .task_first_divergence import scheduling_state_hash
    root=Path(root);p=verify(root);torch_runtime();ready=read(root/'ready.json')
    if not ready['passed'] or ready['plan_sha256']!=digest(root/'plan.json') or ready['source_manifest_sha256']!=digest(root/'source_manifest.json'):raise ValueError('Preflight mismatch')
    original,opts,policies,stable=load_models(p,seed)
    try:
        for state in [s for s in p['states'] if s['seed']==seed]:
            names=[state['id']+'_native']+[state['id']+f'_alt_h{h}' for h in HORIZONS]
            if all((root/'results'/f'{name}.json').exists() for name in names):continue
            atomic_json(root/'worker_status'/f'{seed}.json',{'phase':'reconstruct_state','cell':state['id'],'index':state['index']})
            snapshot,refs,sh=reconstruct(state,policies)
            save_rollout(root,names[0],state,None,0,snapshot,refs,original,policies)
            for h in HORIZONS:
                atomic_json(root/'worker_status'/f'{seed}.json',{'phase':'sequence_suffix','cell':state['id'],'length':h})
                save_rollout(root,state['id']+f'_alt_h{h}',state,1-state['source_choice'],h,snapshot,refs,original,policies)
                if scheduling_state_hash(snapshot)!=sh:raise RuntimeError('Suffix mutated common snapshot')
            print(json.dumps({'seed':seed,'cell_complete':state['id']}),flush=True)
        if model_hash(original,opts,policies)!=stable:raise RuntimeError('Weights or Adam changed')
        verify(root);atomic_json(root/'worker_status'/f'{seed}.json',{'phase':'complete','models_and_optimizers_unchanged':True,'new_training_episodes':0,'optimizer_steps':0})
    except Exception:
        (root/f'failure_{seed}.txt').write_text(traceback.format_exc(),encoding='utf-8');raise


def finalize(root):
    root=Path(root);p=verify(root);rows=[read(f) for f in (root/'results').glob('*.json')]
    expected={(s['id'],None,0) for s in p['states']}|{(s['id'],1-s['source_choice'],h) for s in p['states'] for h in HORIZONS}
    if len(rows)!=192 or {(r['cell'],r['choice'],r['horizon']) for r in rows}!=expected:raise RuntimeError('Sequence coverage incomplete')
    for w in p['windows']:
        status=read(root/'worker_status'/f"{w['seed']}.json")
        if status['phase']!='complete' or not status['models_and_optimizers_unchanged']:raise RuntimeError('Read-only worker completion missing')
    receipt={'states':48,'horizons':HORIZONS,'paired_comparisons':144,'logical_arm_results':288,'physical_main_suffixes':192,
             'native_control_full_schedule_reproductions':sum(r.get('source_schedule_hash_reproduced',False) for r in rows),
             'extra_alternate_L1_technical_suffixes':3,'physical_suffixes_total':195,
             'all_resources_valid':all(r['resource_valid'] for r in rows),'max_sequence_probability_replay_error':max(r['max_sequence_probability_replay_error'] for r in rows),
             'U01_protection_pairs_reused':48,'models_and_optimizers_unchanged':True,'protected_files_unchanged':True,'new_training_episodes':0,'optimizer_steps':0}
    atomic_json(root/'complete.json',receipt);atomic_json(root/'status.json',{'phase':'complete',**receipt});print(json.dumps(receipt),flush=True)


def run(root):
    root=Path(root).resolve();p=verify(root)
    if not read(root/'ready.json')['passed']:raise ValueError('Preflight missing')
    jobs=[]
    for w in p['windows']:
        seed=w['seed'];out=open(root/f'worker_{seed}.log','a',encoding='utf-8');err=open(root/f'worker_{seed}.err','a',encoding='utf-8')
        proc=subprocess.Popen([sys.executable,'-X','utf8',str(root/'source'/'launch.py'),'seed',str(root),'--seed',str(seed)],stdout=out,stderr=err);jobs.append((proc,out,err))
    while any(proc.poll() is None for proc,_,_ in jobs):
        atomic_json(root/'status.json',{'phase':'sequence_counterfactual','physical_completed':len(list((root/'results').glob('*.json'))),'physical_total':192,'new_training_episodes':0,'optimizer_steps':0});sleep(3)
    for proc,out,err in jobs:
        out.close();err.close()
        if proc.returncode:raise RuntimeError('Sequence worker failed; inspect retained logs')
    finalize(root)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','preflight','run','seed','finalize']);p.add_argument('root');p.add_argument('--previous');p.add_argument('--seed',type=int);a=p.parse_args()
    if a.command=='prepare':prepare(a.previous,a.root)
    elif a.command=='preflight':preflight(a.root)
    elif a.command=='seed':run_seed(a.root,a.seed)
    elif a.command=='finalize':finalize(a.root)
    else:run(a.root)


if __name__=='__main__':main()
