"""Frozen, bidirectional task-head segment interventions. No model updates."""
import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter, sleep
import traceback

from .atomic_io import atomic_json
from .paired_common import digest, fingerprint
from .runner import torch_runtime

SEGMENTS=[{'id':1,'start':0,'end':400},{'id':2,'start':400,'end':800},
          {'id':3,'start':800,'end':1200},{'id':4,'start':1200,'end':None}]


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def read_signals(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return [json.loads(line) for line in f]


def gzwrite(path,rows):
    with gzip.open(path,'wt',encoding='utf-8',compresslevel=3) as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')


def verify(root):
    root=Path(root)
    if digest(root/'plan.json')!=(root/'plan.sha256').read_text().strip():raise ValueError('Segment plan changed')
    plan=read(root/'plan.json')
    for path,want in plan['protected_files'].items():
        if digest(path)!=want:raise ValueError('Protected input changed: '+path)
    for name,want in read(root/'source_manifest.json').items():
        if digest(root/'source'/'factory_worker'/name)!=want:raise ValueError('Frozen source changed: '+name)
    return plan


def prepare(previous,root):
    from .task_first_divergence import verify as previous_verify
    previous,root=Path(previous).resolve(),Path(root).resolve();old=previous_verify(previous)
    complete=read(previous/'complete.json')
    if complete['rollouts']!=192 or not complete['models_and_optimizers_unchanged']:raise ValueError('Previous diagnosis incomplete')
    if root.exists():raise ValueError('Use a new directory')
    # Use the archived corrected JSON-resume package, without changing it.
    archived=previous/'execution_v2'/'source'
    for name,want in read(previous/'execution_v2'/'source_manifest.json').items():
        if digest(archived/'factory_worker'/name)!=want:raise ValueError('Previous corrected package changed')
    root.mkdir(parents=True);shutil.copytree(archived/'factory_worker',root/'source'/'factory_worker')
    shutil.copy2(__file__,root/'source'/'factory_worker'/Path(__file__).name)
    protected=dict(old['protected_files']);controls=[]
    for w in old['windows']:
        for case in old['cases']:
            for anchor,bits in [(0,'000'),(1,'110')]:
                uid=f"s{w['seed']}_d{case['data_seed']}_B{bits}"
                result=previous/'results'/f'{uid}.json';signals=previous/'traces'/f'{uid}_signals.jsonl.gz'
                r=read(result)
                grid=Path(old['previous_diagnosis'])/'behavior'/f'{uid}.json'
                if r['schedule_sha256']!=read(grid)['schedule_sha256']:raise ValueError('Fixed-worker native control differs from head grid')
                if r['decisions']<=1200:raise ValueError('Registered segment boundaries exceed this case')
                controls.append({'seed':w['seed'],'data_seed':case['data_seed'],'anchor':anchor,
                                 'result':str(result),'signals':str(signals),'decisions':r['decisions']})
                protected.update({str(p):digest(p) for p in (result,signals,grid)})
    for name in ('plan.json','plan.sha256','complete.json','completion_audit.json','analysis.json','next_step_decision.json','report_manifest.json',
                 'execution_v2/admission.json','execution_v2/source_manifest.json'):
        path=previous/name;protected[str(path)]=digest(path)
    plan={'title':'固定工人头：新旧任务头分段双向切换','date':'2026-11-24','previous':str(previous),
          'parent_training':old['parent_training'],'windows':old['windows'],'cases':old['cases'],'segments':SEGMENTS,
          'anchors':[0,1],'anchor_definition':'0: before task policy except injected after-policy segment. 1: after task policy except rescued before-policy segment.',
          'worker':'Always the BEFORE worker head for each training-seed interval. Recompute its conditional crew on the task actually selected.',
          'critic':'No actor uses critic outputs to choose. Both frozen critics used for read-only value/GAE diagnostics.',
          'control_references':controls,'reused_control_labels':48,'preflight_native_rollouts':6,'segment_rollouts':192,
          'new_training_episodes':0,'optimizer_steps':0,
          'segment_definition':'Zero-based dispatch decision indices [0,400),[400,800),[800,1200),[1200,done). Every unit dispatch counts; no padding, voluntary WAIT or outcome-based boundaries. The physical clock is recorded separately.',
          'matched_prefix':'Before segment entry, reproduce the native anchor decision trace exactly. Only the segment uses the opposite frozen task head; then resume the anchor.',
          'sampling':'Every25th decision within the segment, plus segment entry, cache the full original decision inputs and same-state before/after task rankings; never choose samples by reward.',
          'advantage':'Unchanged full-episode gamma1/lambda.95 GAE and normalization. Compare entry GAE and exact finite suffix return with the native control at the common state. A block intervention does not assign its effect to a single entry action.',
          'primary':'Report each seed x scenario x segment x direction TTC, late orders and delivery reward relative to its own anchor. Keep all results; do not sum block effects or reselect a model.',
          'tolerance':1e-6,'limitations':'Reused8validation cases from4profiles,3warm-start seeds, one template. Bidirectional effects may interact across blocks; decision-index windows differ in physical time after intervention. Finite deterministic returns are not expected action values or an independently tested repair.',
          'protected_files':protected}
    atomic_json(root/'plan.json',plan);(root/'plan.sha256').write_text(digest(root/'plan.json'),encoding='utf-8')
    atomic_json(root/'source_manifest.json',{p.name:digest(p) for p in sorted((root/'source'/'factory_worker').glob('*.py'))})
    project=Path(old['parent_training']).parents[1]
    launch=('import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent))\n'
            'sys.path.insert(1,'+repr(str(project/'_pylib'))+')\nfrom factory_worker.task_segment_switch import main\nif __name__=="__main__":main()\n')
    (root/'source'/'launch.py').write_text(launch,encoding='utf-8')
    for directory in ('results','traces','preflight','worker_status'):(root/directory).mkdir()
    atomic_json(root/'status.json',{'phase':'prepared','segment_rollouts':192,'new_training_episodes':0,'optimizer_steps':0})
    print(json.dumps({'root':str(root),'segment_rollouts':192,'reused_controls':48,'native_preflight':6}))


def load_models(plan,seed):
    from .train_task_work_paired import load_model
    from .task_first_divergence import cp
    torch=torch_runtime();w=next(w for w in plan['windows'] if w['seed']==seed)
    payloads=[torch.load(cp(plan['parent_training'],seed,w[k]),map_location='cpu',weights_only=False) for k in ('before','after')]
    original=[];opts=[]
    for p in payloads:
        m,o=load_model(p,'task_work');m.eval();original.append(m);opts.append(o)
    policies=[]
    for bit in (0,1):
        m,_=load_model(payloads[0],'task_work');state=dict(payloads[0]['state_dict'])
        if bit:state.update({k:v for k,v in payloads[1]['state_dict'].items() if k.startswith('task_actor.')})
        m.load_state_dict(state);m.eval();policies.append(m)
    stable=fingerprint(([m.state_dict() for m in original],[o.state_dict() for o in opts],[m.state_dict() for m in policies]))
    return original,opts,policies,stable


def model_hash(original,opts,policies):
    return fingerprint(([m.state_dict() for m in original],[o.state_dict() for o in opts],[m.state_dict() for m in policies]))


def same_state(d,policies):
    import torch
    g=torch.tensor(d.global_state);t=torch.tensor(d.task_features);e=torch.tensor(d.task_extra_features)
    mask=torch.tensor(d.task_mask,dtype=torch.bool);result={}
    with torch.no_grad():
        for bit,m in enumerate(policies):
            td=m._distributions(g,t,None,task_mask=d.task_mask,task_extra=e)
            rank=m._distributions(g,t,None,task_extra=e).logits.masked_fill(~mask,-1e9)
            top=int(rank.argmax());result[str(bit)]={'task':d.task_ids[top],'chosen_task_logp':float(td.log_prob(torch.tensor(d.task_index))),
                                                     'task_entropy':float(td.entropy()),'state_value':float(m.critic(g).squeeze())}
    return result


def rollout(case,anchor,segment,original,policies,control,control_signals):
    import torch
    from .order_environment import OrderDeliveryEnv,audit_order_schedule
    from .task_work_cache import sample_task_work
    from .task_work_update import advantages_and_targets
    from .task_first_divergence import execute,potential,scheduling_state_hash
    env=OrderDeliveryEnv(case['instance'],case['orders']);trace=[];values=[[],[]];rewards=[];samples=[];previous=0.;entry=None;end_time=None
    start=segment['start'] if segment else None;end=segment['end'] if segment else None
    prefix_checked=0;max_replay=0.
    with torch.no_grad():
        while not env.done:
            env.advance()
            if env.done:break
            i=len(trace);inside=segment is not None and i>=start and (end is None or i<end)
            head=1-anchor if inside else anchor;d=sample_task_work(policies[head],env,True)
            ref=control_signals[i]
            if segment is None or i<start:
                if (env.t,d.task_id,list(d.worker_ids))!=(ref['time'],ref['task'],ref['workers']):raise RuntimeError('Native anchor prefix differs')
                prefix_checked+=1
            if segment is not None and i==start:
                if abs(previous-sum(s['reward'] for s in control_signals[:start]))>1e-10:raise RuntimeError('Common-prefix reward differs')
                entry={'index':i,'time':env.t,'state_sha256':scheduling_state_hash(env),'prefix_return':previous,
                       'native_task':ref['task'],'injected_task':d.task_id,'receipts_at_entry':len(env.receipts)}
            if segment is not None and end is not None and i==end:end_time=env.t
            g=torch.tensor(d.global_state,dtype=torch.float32)
            values[0].append(d.old_value);values[1].append(float(original[1].critic(g).squeeze()))
            if inside and (i==start or i%25==0) and (i==start or sum(d.task_mask)>1):
                lp,_,_=policies[head].evaluate(d);err=abs(float(lp)-d.old_log_probability);max_replay=max(max_replay,err)
                if err>3e-6:raise RuntimeError('Segment sampled probability replay differs')
                ranks=same_state(d,policies)
                if ranks[str(head)]['task']!=d.task_id:raise RuntimeError('Same-state native float32 ranking differs')
                samples.append({'index':i,'time':env.t,'head':head,'decision':asdict(d),'policies':ranks})
            trace.append({'index':i,'time':env.t,'task':d.task_id,'workers':list(d.worker_ids),'head':head,'inside':inside})
            execute(env,d);current,score=potential(env,case);rewards.append(current-previous);previous=current
            if len(trace)>50000:raise RuntimeError('Decision bound')
    resource=audit_order_schedule(env)
    if not resource['valid']:raise RuntimeError(resource['errors'])
    final,score=potential(env,case)
    if not score['all_registered_orders_complete']:raise RuntimeError('Incomplete delivery')
    if len(trace)!=control['decisions']:raise RuntimeError('Dispatch count differs; do not change registered boundaries after seeing outcomes')
    if abs(sum(rewards)-final)>1e-6:raise RuntimeError('Reward telescoping failed')
    if segment is not None and entry is None:raise RuntimeError('Segment entry never reached')
    arrays={}
    for k in (0,1):
        vs=torch.tensor(values[k],dtype=torch.float32);normal,target=advantages_and_targets({'old_value':vs},rewards)
        mc=torch.tensor(rewards,dtype=torch.float32).flip(0).cumsum(0).flip(0)
        arrays[str(k)]={'value':vs,'raw':target-vs,'normalized':normal,'mc_advantage':mc-vs}
    result={'seed':None,'data_seed':case['data_seed'],'scenario':case['scenario'],'anchor':anchor,
            'segment':segment,'decisions':len(trace),'delivery':score,'return':final,'resource_valid':True,
            'makespan_minutes':env.t,'external_person_minutes':env.external_minutes,'schedule_sha256':fingerprint(env.records),
            'native_prefix_decisions_checked':prefix_checked,'max_sampled_probability_replay_error':max_replay,
            'new_training_episodes':0,'optimizer_steps':0}
    if segment is not None:
        i=start;entry['end_index_exclusive']=end if end is not None else len(trace);entry['end_time']=env.t if end_time is None else end_time
        result['entry']=entry;result['entry_signals']={}
        for k in (0,1):
            key=str(k);value=values[k][i];native_value=control_signals[i]['critics'][key]['value']
            if abs(value-native_value)>1e-8:raise RuntimeError('Common-state value differs from native control')
            mc=final-entry['prefix_return']-value;native_mc=control['return']-entry['prefix_return']-native_value
            if abs((mc-native_mc)-(final-control['return']))>1e-8:raise RuntimeError('Block MC contrast differs from finite reward contrast')
            result['entry_signals'][key]={'value':value,'MC_advantage':mc,'native_MC_advantage':native_mc,
                'raw_GAE':float(arrays[key]['raw'][i]),'native_raw_GAE':control_signals[i]['critics'][key]['raw'],
                'normalized_GAE':float(arrays[key]['normalized'][i]),'native_normalized_GAE':control_signals[i]['critics'][key]['normalized']}
        result['effect']={'TTC_delta':score['weighted_tardiness_minutes']-control['delivery']['weighted_tardiness_minutes'],
                          'late_count_delta':score['deadline_violation_count']-control['delivery']['deadline_violation_count'],
                          'return_delta':final-control['return'],'rush_delta':score['expedite_response_minutes']-control['delivery']['expedite_response_minutes']}
        for sample in samples:
            i=sample['index'];sample['signals']={key:{name:float(a[i]) for name,a in fields.items()} for key,fields in arrays.items()}
    signal_rows=({'index':i,'time':d['time'],'task':d['task'],'workers':d['workers'],'head':d['head'],'inside':d['inside'],'reward':rewards[i],
                  'critics':{key:{name:float(a[i]) for name,a in fields.items()} for key,fields in arrays.items()}} for i,d in enumerate(trace))
    return result,signal_rows,env.records,samples


def preflight(root):
    from .diagnose_delivery import compare_original
    root=Path(root);p=verify(root);torch_runtime();receipts=[]
    for w in p['windows']:
        seed=w['seed'];original,opts,policies,stable=load_models(p,seed);case=read(p['cases'][0]['path'])
        for anchor in (0,1):
            spec=next(c for c in p['control_references'] if c['seed']==seed and c['data_seed']==case['data_seed'] and c['anchor']==anchor)
            control=read(spec['result']);signals=read_signals(spec['signals'])
            r,_,records,_=rollout(case,anchor,None,original,policies,control,signals)
            compare_original(r,control)
            if r['schedule_sha256']!=control['schedule_sha256']:raise RuntimeError('Native preflight schedule differs')
            receipt={'seed':seed,'anchor':anchor,'data_seed':case['data_seed'],'original_schedule_hash_reproduced':True,
                     'resource_valid':True,'native_prefix_decisions_checked':r['native_prefix_decisions_checked'],'new_training_episodes':0}
            atomic_json(root/'preflight'/f's{seed}_a{anchor}.json',receipt);receipts.append(receipt)
        if model_hash(original,opts,policies)!=stable:raise RuntimeError('Preflight mutated weights/Adam')
    verify(root);atomic_json(root/'ready.json',{'passed':True,'native_preflight_rollouts':len(receipts),'schedule_hash_reproductions':len(receipts),
                'plan_sha256':digest(root/'plan.json'),'source_manifest_sha256':digest(root/'source_manifest.json'),'optimizer_steps':0})
    print(json.dumps(read(root/'ready.json')),flush=True)


def run_seed(root,seed):
    root=Path(root);p=verify(root);torch_runtime();ready=read(root/'ready.json')
    if not ready['passed'] or ready['plan_sha256']!=digest(root/'plan.json') or ready['source_manifest_sha256']!=digest(root/'source_manifest.json'):raise ValueError('Preflight admission differs')
    original,opts,policies,stable=load_models(p,seed)
    try:
        for ci,spec in enumerate(p['cases']):
            case=read(spec['path']);data=case['data_seed']
            for anchor in (0,1):
                ref=next(c for c in p['control_references'] if c['seed']==seed and c['data_seed']==data and c['anchor']==anchor)
                control=read(ref['result']);signals=read_signals(ref['signals'])
                for segment in p['segments']:
                    q=segment['id'];uid=f's{seed}_d{data}_a{anchor}_q{q}';target=root/'results'/f'{uid}.json'
                    if target.exists():continue
                    atomic_json(root/'worker_status'/f'{seed}.json',{'phase':'segment_rollout','case_index':ci,'data_seed':data,'anchor':anchor,'segment':q})
                    t0=perf_counter();r,signal_rows,schedule,samples=rollout(case,anchor,segment,original,policies,control,signals)
                    r.update(seed=seed,elapsed_seconds=perf_counter()-t0,same_state_samples=len(samples),control_result_sha256=digest(ref['result']))
                    gzwrite(root/'traces'/f'{uid}_signals.jsonl.gz',signal_rows);gzwrite(root/'traces'/f'{uid}_schedule.jsonl.gz',schedule)
                    gzwrite(root/'traces'/f'{uid}_samples.jsonl.gz',samples);atomic_json(target,r)
            print(json.dumps({'seed':seed,'cases_complete':ci+1,'segment_rollouts':(ci+1)*8}),flush=True)
        if model_hash(original,opts,policies)!=stable:raise RuntimeError('Segment audit mutated weights/Adam')
        verify(root);atomic_json(root/'worker_status'/f'{seed}.json',{'phase':'complete','models_and_optimizers_unchanged':True,'segment_rollouts':64,'new_training_episodes':0,'optimizer_steps':0})
    except Exception:
        (root/f'failure_{seed}.txt').write_text(traceback.format_exc(),encoding='utf-8');raise


def finalize(root):
    root=Path(root);p=verify(root);rows=[read(f) for f in (root/'results').glob('*.json')]
    expected={(w['seed'],c['data_seed'],a,q['id']) for w in p['windows'] for c in p['cases'] for a in (0,1) for q in p['segments']}
    actual={(r['seed'],r['data_seed'],r['anchor'],r['segment']['id']) for r in rows}
    if actual!=expected or len(rows)!=192:raise RuntimeError('Segment coverage incomplete')
    for w in p['windows']:
        s=read(root/'worker_status'/f"{w['seed']}.json")
        if s['phase']!='complete' or not s['models_and_optimizers_unchanged']:raise RuntimeError('Read-only worker completion missing')
    receipt={'segment_rollouts':192,'reused_native_controls':48,'fresh_native_preflight':6,'all_resources_valid':all(r['resource_valid'] for r in rows),
             'all_native_prefixes_reproduced':all(r['native_prefix_decisions_checked']==r['segment']['start'] for r in rows),
             'sampled_same_state_decisions':sum(r['same_state_samples'] for r in rows),
             'max_sampled_probability_replay_error':max(r['max_sampled_probability_replay_error'] for r in rows),
             'models_and_optimizers_unchanged':True,'protected_files_unchanged':True,'new_training_episodes':0,'optimizer_steps':0}
    atomic_json(root/'complete.json',receipt);atomic_json(root/'status.json',{'phase':'complete',**receipt});print(json.dumps(receipt),flush=True)


def run(root):
    root=Path(root).resolve();p=verify(root)
    if not (root/'ready.json').exists():raise ValueError('Run preflight first')
    jobs=[]
    for w in p['windows']:
        seed=w['seed'];out=open(root/f'worker_{seed}.log','a',encoding='utf-8');err=open(root/f'worker_{seed}.err','a',encoding='utf-8')
        proc=subprocess.Popen([sys.executable,'-X','utf8',str(root/'source'/'launch.py'),'seed',str(root),'--seed',str(seed)],stdout=out,stderr=err)
        jobs.append((proc,out,err))
    while any(proc.poll() is None for proc,_,_ in jobs):
        atomic_json(root/'status.json',{'phase':'segment_counterfactual','completed':len(list((root/'results').glob('*.json'))),'total':192,'new_training_episodes':0,'optimizer_steps':0});sleep(3)
    for proc,out,err in jobs:
        out.close();err.close()
        if proc.returncode:raise RuntimeError('Segment worker failed; inspect retained logs')
    finalize(root)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','preflight','run','seed','finalize']);p.add_argument('root');p.add_argument('--previous');p.add_argument('--seed',type=int);a=p.parse_args()
    if a.command=='prepare':prepare(a.previous,a.root)
    elif a.command=='preflight':preflight(a.root)
    elif a.command=='seed':run_seed(a.root,a.seed)
    elif a.command=='finalize':finalize(a.root)
    else:run(a.root)


if __name__=='__main__':main()
