"""Single-task interventions at common-prefix states, using frozen policies.

No optimizer, sampling, training or checkpoint reselection is performed.
"""
import argparse
from dataclasses import asdict, replace
import gzip
from itertools import product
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


def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))


def gzwrite(path, rows):
    with gzip.open(path,'wt',encoding='utf-8',compresslevel=3) as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')


def cp(parent, seed, ep):
    return Path(parent)/'models'/'task_work'/f'seed_{seed}'/('step0.pt' if ep==0 else f'checkpoint_{ep:03d}.pt')


def verify(root):
    root=Path(root)
    if digest(root/'plan.json')!=(root/'plan.sha256').read_text().strip():raise ValueError('Plan changed')
    p=read(root/'plan.json')
    for path,want in p['protected_files'].items():
        if digest(path)!=want:raise ValueError('Protected input changed: '+path)
    for name,want in read(root/'source_manifest.json').items():
        if digest(root/'source'/'factory_worker'/name)!=want:raise ValueError('Frozen source changed: '+name)
    return p


def prepare(previous, root):
    from .audit_task_work_drift import verify as verify_previous
    previous=Path(previous).resolve();root=Path(root).resolve()
    p=verify_previous(previous)
    if not read(previous/'complete.json')['protected_files_unchanged']:raise ValueError('Previous audit incomplete')
    if root.exists():raise ValueError('Use a new directory')
    root.mkdir(parents=True)
    shutil.copytree(previous/'source'/'factory_worker',root/'source'/'factory_worker')
    shutil.copy2(__file__,root/'source'/'factory_worker'/Path(__file__).name)
    protected=dict(p['protected_files'])
    paths=[previous/n for n in ('plan.json','plan.sha256','source_manifest.json','complete.json','completion_audit.json','analysis.json','next_step_decision.json')]
    for w in p['windows']:
        for case in p['cases']:
            for bits in ('000','111'):
                paths.append(previous/'behavior'/f"s{w['seed']}_d{case['data_seed']}_B{bits}.json")
                paths.append(previous/'traces'/f"s{w['seed']}_d{case['data_seed']}_B{bits}_decisions.jsonl.gz")
    protected.update({str(path):digest(path) for path in paths})
    plan={'title':'首次任务分歧的单动作反事实续跑','date':'2026-11-24','previous_diagnosis':str(previous),
          'parent_training':p['parent'],'windows':[{k:w[k] for k in ('seed','before','after')} for w in p['windows']],
          'cases':p['cases'],'bits':['forced_task (0=old/1=new)','continuation_task_head (0=before/1=after)','worker_head (0=before/1=after)'],
          'states':24,'branches_per_state':8,'total_rollouts':192,'new_training_episodes':0,'optimizer_steps':0,
          'state_rule':'Follow the before policy. Stop at the FIRST same-state task argmax disagreement with the after policy. Prefix uses original before actions and must reproduce stored trace. Do not choose a state by outcome.',
          'intervention':'Force old/new eligible task exactly once. Crew is freshly chosen conditionally for the executed task. Then follow the fixed continuation task and worker heads; no repeated intervention or best-of scheduling.',
          'controls':'Old-task/before-continuation/before-worker reproduces original before schedule. New-task/after-continuation/after-worker reproduces original after if no worker-prefix disagreement; otherwise explicitly mark matched-prefix limitation.',
          'advantage':'Apply unchanged gamma1/lambda.95 full-episode GAE and normalization with each frozen before/after critic; compare raw GAE contrasts and sampled suffix return minus common-state value. Diagnostic validation rollouts are not original sampled PPO training caches.',
          'primary':'Within fixed continuation and worker, new-minus-old TTC, late counts and cumulative delivery reward. Old continuation/old worker is primary; report all4 continuation/worker contexts and individual cases.',
          'sign_tolerance':1e-6,'limitations':'Reused8validation cases, warm starts, deterministic fixed-policy interventions, one first-divergence state per case; finite continuation returns are not expected action values. No superiority, repair, training or selection claim.',
          'protected_files':protected}
    atomic_json(root/'plan.json',plan);(root/'plan.sha256').write_text(digest(root/'plan.json'),encoding='utf-8')
    atomic_json(root/'source_manifest.json',{f.name:digest(f) for f in sorted((root/'source'/'factory_worker').glob('*.py'))})
    project=Path(p['parent']).parents[1]
    launch=('import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent))\n'
            'sys.path.insert(1,'+repr(str(project/'_pylib'))+')\nfrom factory_worker.task_first_divergence import main\nif __name__=="__main__": main()\n')
    (root/'source'/'launch.py').write_text(launch,encoding='utf-8')
    for d in ('states','results','traces','worker_status'):(root/d).mkdir()
    atomic_json(root/'status.json',{'phase':'prepared','total_rollouts':192,'new_training_episodes':0,'optimizer_steps':0})
    print(json.dumps({'root':str(root),'states':24,'rollouts':192,'new_training_episodes':0}))


def scheduling_state_hash(env):
    return fingerprint((env.t,env.records,env.completed,env.committed,env.events,sorted(env.busy_workers),
                        env.worker_load,env.receipts,env.family_daily,env.family_active,env.family_external))


def execute(env,d):
    from .order_environment import WAIT
    if d.task_id==WAIT:raise ValueError('Guidance must exclude voluntary WAIT')
    env.start(d.task_id,d.worker_ids);env.advance()


def potential(env,case):
    from .delivery_objective import score_deliveries
    from .delivery_learning import delivery_return
    score=score_deliveries(case['orders'],env.receipts,env.t)
    return delivery_return(score,env.horizon),score


def find_state(case, before, after, expected):
    from .order_environment import OrderDeliveryEnv
    from .task_work_cache import sample_task_work
    env=OrderDeliveryEnv(case['instance'],case['orders']);prefix=[];previous=0.;worker_differences=[]
    while not env.done:
        env.advance()
        if env.done:break
        old=sample_task_work(before,env,True);new=sample_task_work(after,env,True)
        ref=expected[len(prefix)]
        if (old.task_id,list(old.worker_ids),env.t)!=(ref['task'],ref['workers'],ref['time']):
            raise RuntimeError('Before prefix does not reproduce stored decision trace')
        if old.task_id!=new.task_id:
            return {'index':len(prefix),'time':env.t,'old_task':old.task_id,'new_task':new.task_id,
                    'prefix':prefix,'prefix_return':previous,'scheduling_state_sha256':scheduling_state_hash(env),
                    'worker_prefix_disagreements':worker_differences,'before_decision':asdict(old),'after_decision':asdict(new)}
        if old.worker_ids!=new.worker_ids:worker_differences.append(len(prefix))
        prefix.append({'task':old.task_id,'workers':list(old.worker_ids),'time':env.t})
        execute(env,old);previous,_=potential(env,case)
    raise RuntimeError('No same-state task disagreement; retain failure, do not substitute a later favorable state')


def forced_decision(model,env,task_id):
    """Use original cached sampler inputs; replace only task, recompute its crew."""
    import torch
    from .task_work_cache import sample_task_work,validate_cache
    d=sample_task_work(model,env,True)
    ti=d.task_ids.index(task_id)
    if not d.task_mask[ti]:raise ValueError('Forced task outside original eligible support')
    if ti==d.task_index:return d
    crews=tuple(tuple(c) for c in env.crew_options_for_action(task_id))
    cf=[list(row) for row in env.crew_features_for_action(task_id,crews)]
    g=torch.tensor(d.global_state,dtype=torch.float32);t=torch.tensor(d.task_features,dtype=torch.float32)
    e=torch.tensor(d.task_extra_features,dtype=torch.float32);c=torch.tensor(cf,dtype=torch.float32)
    with torch.no_grad():
        td,cd=model._distributions(g,t,c,ti,task_mask=d.task_mask,task_extra=e)
        ci=int(cd.logits.argmax());tlp=float(td.log_prob(torch.tensor(ti)));clp=float(cd.log_prob(torch.tensor(ci)))
    result=replace(d,task_index=ti,crew_index=ci,task_id=task_id,worker_ids=crews[ci],crew_ids=crews,
                   crew_features=cf,old_log_probability=tlp+clp,old_task_log_probability=tlp,old_crew_log_probability=clp)
    validate_cache(result);return result


def preference(state,before,after):
    import torch
    d=state['before_decision'];g=torch.tensor(d['global_state']);t=torch.tensor(d['task_features']);e=torch.tensor(d['task_extra_features'])
    ids=d['task_ids'];old=ids.index(state['old_task']);new=ids.index(state['new_task'])
    result={}
    with torch.no_grad():
        for name,m in [('before',before),('after',after)]:
            td=m._distributions(g,t,None,task_mask=d['task_mask'],task_extra=e)
            result[name]={'old_task_logp':float(td.log_prob(torch.tensor(old))),'new_task_logp':float(td.log_prob(torch.tensor(new))),
                          'new_minus_old_logp':float(td.logits[new]-td.logits[old]),'state_value':float(m.critic(g).squeeze())}
    result['relative_new_task_logp_gain']=result['after']['new_minus_old_logp']-result['before']['new_minus_old_logp']
    return result


def rollout(case,state,bits,before,after,continuation):
    import torch
    from .order_environment import OrderDeliveryEnv,audit_order_schedule
    from .task_work_cache import sample_task_work
    from .task_work_update import advantages_and_targets
    env=OrderDeliveryEnv(case['instance'],case['orders']);rewards=[];values=[[],[]];trace=[];previous=0.;forced_cache=None
    with torch.no_grad():
        while not env.done:
            env.advance()
            if env.done:break
            step=len(trace)
            if step<state['index']:
                d=sample_task_work(before,env,True);ref=state['prefix'][step]
                if (env.t,d.task_id,list(d.worker_ids))!=(ref['time'],ref['task'],ref['workers']):raise RuntimeError('Prefix changed')
            elif step==state['index']:
                if scheduling_state_hash(env)!=state['scheduling_state_sha256']:raise RuntimeError('Intervention state differs')
                if abs(previous-state['prefix_return'])>1e-12:raise RuntimeError('Prefix reward differs')
                d=forced_decision(continuation,env,state['old_task'] if bits[0]=='0' else state['new_task'])
                forced_cache=asdict(d)
                lp,_,_=continuation.evaluate(d)
                error=abs(float(lp)-d.old_log_probability)
                if error>3e-6:raise RuntimeError('Forced action probability replay failed')
            else:d=sample_task_work(continuation,env,True)
            g=torch.tensor(d.global_state,dtype=torch.float32)
            # Every hybrid critic is the before critic, independent of behavior.
            values[0].append(d.old_value);values[1].append(float(after.critic(g).squeeze()))
            trace.append({'index':step,'time':env.t,'task':d.task_id,'workers':list(d.worker_ids)})
            execute(env,d);current,score=potential(env,case);rewards.append(current-previous);previous=current
            if len(trace)>50000:raise RuntimeError('Decision limit')
    audit=audit_order_schedule(env)
    if not audit['valid']:raise RuntimeError(audit['errors'])
    final,score=potential(env,case)
    if not score['all_registered_orders_complete']:raise RuntimeError('Incomplete delivery')
    if abs(sum(rewards)-final)>1e-6:raise RuntimeError('Reward telescoping mismatch')
    index=state['index'];suffix=sum(rewards[index:]);signals={};arrays={}
    for which in (0,1):
        vs=torch.tensor(values[which],dtype=torch.float32)
        normalized,targets=advantages_and_targets({'old_value':vs},rewards)
        raw=targets-vs;mc=torch.tensor(rewards,dtype=torch.float32).flip(0).cumsum(0).flip(0)
        arrays[str(which)]={'value':vs,'raw':raw,'normalized':normalized,'mc_advantage':mc-vs}
        signals[str(which)]={'state_value':values[which][index],'suffix_MC_return':suffix,
                             'MC_advantage':suffix-values[which][index],
                             'raw_GAE':float(raw[index]),'normalized_GAE':float(normalized[index]),
                             'raw_GAE_minus_MC_advantage':float(raw[index])-(suffix-values[which][index])}
    result={'data_seed':case['data_seed'],'scenario':case['scenario'],'bits':bits,'decisions':len(trace),
            'delivery':score,'makespan_minutes':env.t,'return':final,'external_person_minutes':env.external_minutes,
            'resource_valid':True,'schedule_sha256':fingerprint(env.records),
            'first_divergence_index':index,'forced_task':forced_cache['task_id'],'forced_workers':forced_cache['worker_ids'],
            'forced_probability_replay_error':error,'prefix_return':state['prefix_return'],'suffix_cumulative_reward':suffix,
            'critics':signals,'new_training_episodes':0,'optimizer_steps':0}
    signal_rows=({'index':i,'time':d['time'],'task':d['task'],'workers':d['workers'],'reward':rewards[i],
                  'critics':{k:{name:float(a[i]) for name,a in fields.items()} for k,fields in arrays.items()}} for i,d in enumerate(trace))
    return result,signal_rows,env.records,forced_cache


def run_seed(root,seed,limit_cases=None):
    root=Path(root);plan=verify(root);torch=torch_runtime()
    from .train_task_work_paired import load_model
    from .diagnose_delivery import compare_original
    w=next(w for w in plan['windows'] if w['seed']==seed);parent=Path(plan['parent_training']);previous=Path(plan['previous_diagnosis'])
    payloads=[torch.load(cp(parent,seed,w[key]),map_location='cpu',weights_only=False) for key in ('before','after')]
    before,old_opt=load_model(payloads[0],'task_work');after,new_opt=load_model(payloads[1],'task_work');before.eval();after.eval()
    stable=fingerprint((before.state_dict(),after.state_dict(),old_opt.state_dict(),new_opt.state_dict()))
    continuations={}
    for task,worker in product('01',repeat=2):
        m,_=load_model(payloads[0],'task_work');s=dict(payloads[0]['state_dict'])
        for prefix,bit in [('task_actor.',task),('worker_actor.',worker)]:
            if bit=='1':s.update({k:v for k,v in payloads[1]['state_dict'].items() if k.startswith(prefix)})
        m.load_state_dict(s);m.eval();continuations[task+worker]=m
    original_fingerprints={k:fingerprint(m.state_dict()) for k,m in continuations.items()}
    try:
        for ci,spec in enumerate(plan['cases']):
            if limit_cases is not None and ci>=limit_cases:break
            case=read(spec['path']);data=case['data_seed'];state_path=root/'states'/f's{seed}_d{data}.json'
            with gzip.open(previous/'traces'/f's{seed}_d{data}_B000_decisions.jsonl.gz','rt',encoding='utf-8') as f:expected=[json.loads(line) for line in f]
            state=find_state(case,before,after,expected);state.update(seed=seed,data_seed=data,scenario=case['scenario'],window=[w['before'],w['after']])
            state['preference']=preference(state,before,after)
            if state_path.exists():
                # JSON arrays intentionally normalize tuple cache fields. Compare
                # like representations, keeping all numeric/identity checks.
                if read(state_path)!=json.loads(json.dumps(state)):raise RuntimeError('Registered first state changed on resume')
            else:atomic_json(state_path,state)
            for bits in (''.join(b) for b in product('01',repeat=3)):
                uid=f's{seed}_d{data}_B{bits}';target=root/'results'/f'{uid}.json'
                if target.exists():continue
                atomic_json(root/'worker_status'/f'{seed}.json',{'phase':'counterfactual_suffix','data_seed':data,'case_index':ci,'bits':bits})
                t0=perf_counter();model=continuations[bits[1:]]
                result,signals,records,cache=rollout(case,state,bits,before,after,model)
                result.update(seed=seed,elapsed_seconds=perf_counter()-t0,window=state['window'],diagnostic_runner_sha256=digest(__file__))
                if bits=='000' or bits=='111' and not state['worker_prefix_disagreements']:
                    ref=read(previous/'behavior'/f's{seed}_d{data}_B{bits}.json');compare_original(result,ref)
                    if result['schedule_sha256']!=ref['schedule_sha256']:raise RuntimeError('Original endpoint schedule hash not reproduced')
                    result['original_endpoint_reproduced']=True
                gzwrite(root/'traces'/f'{uid}_signals.jsonl.gz',signals);gzwrite(root/'traces'/f'{uid}_schedule.jsonl.gz',records)
                atomic_json(root/'traces'/f'{uid}_forced_cache.json',cache);atomic_json(target,result)
            print(json.dumps({'seed':seed,'cases_completed':ci+1,'first_divergence_index':state['index'],'time':state['time']}),flush=True)
        if fingerprint((before.state_dict(),after.state_dict(),old_opt.state_dict(),new_opt.state_dict()))!=stable:raise RuntimeError('Weights or Adam mutated')
        if {k:fingerprint(m.state_dict()) for k,m in continuations.items()}!=original_fingerprints:raise RuntimeError('Frozen continuation mutated')
        verify(root)
        atomic_json(root/'worker_status'/f'{seed}.json',{'phase':'preflight_complete' if limit_cases else 'complete','models_and_optimizers_unchanged':True,'optimizer_steps':0})
    except Exception:
        (root/f'failure_{seed}.txt').write_text(traceback.format_exc(),encoding='utf-8');raise


def run(root):
    root=Path(root).resolve();p=verify(root);jobs=[]
    for w in p['windows']:
        seed=w['seed'];out=open(root/f'worker_{seed}.log','a',encoding='utf-8');err=open(root/f'worker_{seed}.err','a',encoding='utf-8')
        proc=subprocess.Popen([sys.executable,'-X','utf8',str(root/'source'/'launch.py'),'seed',str(root),'--seed',str(seed)],stdout=out,stderr=err)
        jobs.append((proc,out,err))
    while any(proc.poll() is None for proc,_,_ in jobs):
        atomic_json(root/'status.json',{'phase':'fixed_model_counterfactual','states_found':len(list((root/'states').glob('*.json'))),
                    'rollouts_completed':len(list((root/'results').glob('*.json'))),'total_rollouts':192,'optimizer_steps':0,'new_training_episodes':0})
        sleep(3)
    for proc,out,err in jobs:
        out.close();err.close()
        if proc.returncode:raise RuntimeError('A branch worker failed; inspect retained logs')
    finalize(root)


def finalize(root):
    root=Path(root);verify(root)
    for seed in (730,731,732):
        status=read(root/'worker_status'/f'{seed}.json')
        if status['phase']!='complete' or not status.get('models_and_optimizers_unchanged'):raise RuntimeError('Read-only worker completion missing')
    rows=[read(f) for f in (root/'results').glob('*.json')]
    if len(rows)!=192 or len(list((root/'states').glob('*.json')))!=24:raise RuntimeError('Coverage incomplete')
    receipt={'states':24,'rollouts':192,'original_endpoint_reproductions':sum(r.get('original_endpoint_reproduced',False) for r in rows),
             'all_resources_valid':all(r['resource_valid'] for r in rows),'max_forced_action_replay_error':max(r['forced_probability_replay_error'] for r in rows),
             'protected_files_unchanged':True,'models_and_optimizers_unchanged':True,'optimizer_steps':0,'new_training_episodes':0}
    atomic_json(root/'complete.json',receipt);atomic_json(root/'status.json',{'phase':'complete',**receipt})
    print(json.dumps(receipt),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run','seed','finalize']);p.add_argument('root');p.add_argument('--previous');p.add_argument('--seed',type=int);p.add_argument('--limit-cases',type=int);a=p.parse_args()
    if a.command=='prepare':prepare(a.previous,a.root)
    elif a.command=='seed':run_seed(a.root,a.seed,a.limit_cases)
    elif a.command=='finalize':finalize(a.root)
    else:run(a.root)


if __name__=='__main__':main()
