"""Frozen 2x2x2 task/WAIT/crew interventions; no learning or new sampling."""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import product,permutations
import argparse
import json
from pathlib import Path
import traceback

from .atomic_io import atomic_json
from .order_environment import OrderDeliveryEnv,WAIT,audit_order_schedule
from .delivery_objective import score_deliveries
from .delivery_learning import delivery_return,episode
from .runner import torch_runtime

MODES=[''.join(bits) for bits in product('PE','PW','PF')]
# Position 0: P=policy non-WAIT rank, E=EDD rank.
# Position 1: P=policy's original WAIT gate, W=work-conserving (no voluntary WAIT).
# Position 2: P=conditional policy crew, F=fastest currently feasible crew.


def digest(path):return sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def fastest(env,oid,options):
    return min(options,key=lambda c:(env.processing_duration(oid,c),sum(env.worker_load[w] for w in c),c))


def choose(env,model,mode):
    """WAIT gate and non-WAIT ordering are intervened on independently."""
    import torch
    ids=env.action_ids();nonwait=[i for i,k in enumerate(ids) if k!=WAIT]
    if not nonwait:raise ValueError('Advance to a resource-feasible task before requesting a decision')
    edd=min(nonwait,key=lambda i:(env.specs[env.operations[ids[i]]['order_id']]['due_minutes'],
                                 env.operations[ids[i]]['order_id'],env.operations[ids[i]]['family']))
    gf=env.global_features();tf=env.task_features(ids)
    g=torch.tensor(gf,dtype=torch.float32);t=torch.tensor(tf,dtype=torch.float32)
    td=model._distributions(g,t,None)
    original_index=int(td.logits.argmax())
    learned_rank=max(nonwait,key=lambda i:float(td.logits[i]))
    original_wait=ids[original_index]==WAIT
    take_wait=mode[1]=='P' and original_wait
    ti=original_index if take_wait else learned_rank if mode[0]=='P' else edd
    oid=ids[ti]
    common={'time':env.t,'ready_tasks':len(nonwait),'observed_ready_orders':sorted({env.operations[ids[i]]['order_id'] for i in nonwait}),
            'learned_rank':ids[learned_rank],'edd_task':ids[edd],
            'learned_rank_order':env.operations[ids[learned_rank]]['order_id'],
            'edd_order':env.operations[ids[edd]]['order_id'],
            'original_wait_gate':original_wait,'executed_wait':take_wait,'task':oid,
            'busy_workers':len(env.busy_workers)}
    if oid==WAIT:return oid,(),common
    options=env.crew_options_for_action(oid)
    cf=env.crew_features_for_action(oid,options);c=torch.tensor(cf,dtype=torch.float32)
    # Re-evaluate the conditional actor on the task actually executed, including
    # forced EDD tasks. Never reuse the crew predicted for a different task.
    _,cd=model._distributions(g,t,c,ti)
    policy_crew=options[int(cd.logits.argmax())]
    fast=fastest(env,oid,options)
    crew=policy_crew if mode[2]=='P' else fast
    duration=env.processing_duration(oid,crew);minimum=env.processing_duration(oid,fast)
    op=env.operations[oid];order=env.specs[op['order_id']]
    earliest=env.specs[env.operations[ids[edd]]['order_id']]['due_minutes']
    common.update(order=op['order_id'],family=op['family'],crew=list(crew),crew_options=len(options),
                  duration=duration,fastest_duration=minimum,duration_excess=max(0.0,duration-minimum),
                  same_fastest_crew=crew==fast,earliest_due_bypassed=order['due_minutes']>earliest+1e-8,
                  chosen_due=order['due_minutes'],earliest_ready_due=earliest,
                  observed_urgent=bool(order['urgent'] and order['expedite_request_minutes']<=env.t))
    return oid,crew,common


def rollout(case,model,mode,selector=None):
    import torch
    env=OrderDeliveryEnv(case['instance'],case['orders']);trace=[]
    with torch.inference_mode():
        while not env.done:
            env.advance()
            if env.done:break
            oid,crew,entry=(selector or choose)(env,model,mode)
            if oid==WAIT:entry['explicit_wait_minutes']=env.wait()
            else:env.start(oid,crew);entry['explicit_wait_minutes']=0.0
            after_action=env.t;env.advance()
            entry['automatic_advance_minutes']=env.t-after_action
            trace.append(entry)
            if len(trace)>50000:raise RuntimeError('Decision limit')
    audit=audit_order_schedule(env)
    if not audit['valid']:raise RuntimeError(audit['errors'])
    score=score_deliveries(case['orders'],env.receipts,env.t)
    if not score['all_registered_orders_complete']:raise RuntimeError('Incomplete delivery')
    starts=[r for r in trace if not r['executed_wait']]
    crew_person=defaultdict(float)
    for r in env.records:
        for w in r['workers']:crew_person[env.workers[w].get('team','external')]+=r['end']-r['start']
    metrics={'explicit_wait_count':sum(r['executed_wait'] for r in trace),
             'explicit_wait_minutes':sum(r['explicit_wait_minutes'] for r in trace),
             'automatic_advance_minutes':sum(r['automatic_advance_minutes'] for r in trace),
             'earliest_due_bypassed_count':sum(r['earliest_due_bypassed'] for r in starts),
             'learned_rank_cross_order_disagreements':sum(r['learned_rank_order']!=r['edd_order'] for r in trace),
             'slower_crew_count':sum(r['duration_excess']>1e-8 for r in starts),
             'sum_duration_excess_minutes':sum(r['duration_excess'] for r in starts),
             'sum_excess_person_minutes':sum(r['duration_excess']*len(r['crew']) for r in starts),
             'operation_starts':len(starts),'crew_person_minutes_by_team':dict(crew_person)}
    schedule_hash=sha256(json.dumps(env.records,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    result={'data_seed':case['data_seed'],'scenario':case['scenario'],'mode':mode,'decisions':len(trace),
            'resource_valid':True,'delivery':score,'makespan_minutes':env.t,
            'return':delivery_return(score,env.horizon),'external_person_minutes':env.external_minutes,
            'schedule_sha256':schedule_hash,'diagnostics':metrics}
    return result,trace,env


def compare_original(result,reference):
    for key in ('decisions','makespan_minutes','return','external_person_minutes'):
        if abs(result[key]-reference[key])>1e-7:raise RuntimeError(f'Original branch does not reproduce {key}')
    if result['delivery']!=reference['delivery']:raise RuntimeError('Original branch delivery mismatch')


def prepare(source_run,root):
    import shutil
    source_run=Path(source_run).resolve();root=Path(root).resolve()
    if root.exists():raise ValueError('Use a new diagnostic directory')
    protocol=json.loads((source_run/'protocol.json').read_text(encoding='utf-8'))
    selections=[json.loads((source_run/f'seed_{s}'/'selection.json').read_text(encoding='utf-8')) for s in protocol['training_seeds']]
    cases=[]
    for split,seed_key,scenario_key in [('validation','validation_data_seeds','validation_scenarios'),('test','test_data_seeds','test_scenarios')]:
        for d,s in zip(protocol[seed_key],protocol[scenario_key]):
            path=source_run/'datasets'/split/f'case_{s}_{d}.json'
            cases.append({'split':split,'data_seed':d,'scenario':s,'path':str(path),'sha256':digest(path)})
    for s in selections:s['sha256']=digest(s['checkpoint'])
    root.mkdir(parents=True)
    shutil.copytree(source_run/'source'/'factory_worker',root/'source'/'factory_worker')
    shutil.copy2(__file__,root/'source'/'factory_worker'/'diagnose_delivery.py')
    manifest={p.name:digest(p) for p in sorted((root/'source'/'factory_worker').glob('*.py'))}
    atomic_json(root/'source_manifest.json',manifest)
    atomic_json(root/'plan.json',{'source_run':str(source_run),'models':selections,'cases':cases,'modes':MODES,
                'logical_results':len(selections)*len(cases)*len(MODES),'training_updates':0,
                'mode_definition':{'position_0':'P frozen learned non-WAIT ranking / E EDD',
                                   'position_1':'P original full-policy WAIT gate / W disable voluntary WAIT only',
                                   'position_2':'P actual-task conditional frozen worker / F current fastest feasible crew'},
                'scope':'Frozen-policy rollout interventions; no training, no due-date/candidate/environment change',
                'original_replay':'All PPP outcomes must reproduce prior scores; one complete trace checked against original episode()',
                'test_reuse':'Previous test cases are diagnostic inputs now; any later performance claim needs new held-out cases',
                'attribution':'Cross all factors; report joint interactions and permutation-averaged marginal effects, not independent additive causal claims',
                'duplicates':'EW F (EWF) is model-independent; logical rows retain each seed, one unique schedule reused per case'})
    atomic_json(root/'status.json',{'phase':'prepared','completed':0,'total':len(selections)*len(cases)*len(MODES)})
    launcher="import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent))\nsys.path.insert(1,"+repr(str(source_run.parent.parent/'_pylib'))+")\nfrom factory_worker.diagnose_delivery import main\nmain()\n"
    (root/'source'/'launch.py').write_text(launcher,encoding='utf-8')
    print(json.dumps({'run_dir':str(root),'logical_results':len(selections)*len(cases)*len(MODES)},ensure_ascii=False))


def run(root):
    root=Path(root);plan=json.loads((root/'plan.json').read_text(encoding='utf-8'))
    if (root/'complete.json').exists():raise ValueError('Diagnostic already complete')
    torch=torch_runtime()
    from .policy import WorkerCooperativePolicy
    old=Path(plan['source_run']);test=read_jsonl(old/'test.jsonl');validation=read_jsonl(old/'validation.jsonl')
    references={}
    for model in plan['models']:
        seed=model['training_seed'];ep=model['episode']
        for r in test:
            if r.get('training_seed')==seed and r.get('checkpoint_kind')=='selected':references[(seed,r['data_seed'])]=r
        for r in validation:
            if r['training_seed']==seed and r['episode']==ep:references[(seed,r['data_seed'])]=r
    for c in plan['cases']:
        if digest(c['path'])!=c['sha256']:raise RuntimeError('Case file changed')
    root.joinpath('results').mkdir(exist_ok=True);root.joinpath('traces').mkdir(exist_ok=True)
    cache={};completed=0;anchor=False
    try:
        # Model-independent EWF can be shared, without counting it as a new
        # independent observation for each seed.
        for spec in plan['models']:
            if digest(spec['checkpoint'])!=spec['sha256']:raise RuntimeError('Checkpoint file changed')
            ckpt=torch.load(spec['checkpoint'],map_location='cpu',weights_only=False)
            model=WorkerCooperativePolicy(20,12,22);model.load_state_dict(ckpt['state_dict']);model.eval()
            for p in model.parameters():p.requires_grad_(False)
            weights={k:v.detach().clone() for k,v in model.state_dict().items()}
            seed=spec['training_seed']
            for entry in plan['cases']:
                case=json.loads(Path(entry['path']).read_text(encoding='utf-8'));data_seed=case['data_seed']
                for mode in plan['modes']:
                    name=f's{seed}_d{data_seed}_{mode}'
                    atomic_json(root/'status.json',{'phase':'rollout','completed':completed,'total':plan['logical_results'],
                                'training_seed':seed,'data_seed':data_seed,'mode':mode})
                    uid=f'd{data_seed}_{mode}'+('' if mode=='EWF' else f'_s{seed}')
                    result_path=root/'results'/f'{name}.json'
                    if result_path.exists():
                        result=json.loads(result_path.read_text(encoding='utf-8'))
                    elif uid in cache:
                        result={**cache[uid],'training_seed':seed,'reused_schedule':True}
                        atomic_json(result_path,result)
                    else:
                        result,trace,env=rollout(case,model,mode)
                        if mode=='PPP':
                            compare_original(result,references[(seed,data_seed)])
                            if not anchor:
                                _,_,r,original=episode(case,model,deterministic=True)
                                if env.records!=original.records:raise RuntimeError('Original full action/schedule replay mismatch')
                                anchor=True
                                atomic_json(root/'original_trace_anchor.json',{'training_seed':seed,'data_seed':data_seed,
                                            'schedule_sha256':result['schedule_sha256'],'full_records_equal':True})
                            result['original_score_reproduced']=True
                        if mode=='EWF' and entry['split']=='test':
                            compare_original(result,next(r for r in test if r['method']=='edd' and r['data_seed']==data_seed))
                        result.update(training_seed=seed,checkpoint_episode=spec['episode'],split=entry['split'],
                                      evaluation_id=uid,reused_schedule=False)
                        trace_path=root/'traces'/f'{uid}.jsonl'
                        trace_path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in trace),encoding='utf-8')
                        atomic_json(result_path,result)
                    # A reused model-independent schedule still has an explicit
                    # logical label for the current model and selected epoch.
                    result.update(training_seed=seed,checkpoint_episode=spec['episode'],split=entry['split'])
                    if result.get('reused_schedule'):atomic_json(result_path,result)
                    cache[uid]=result;completed+=1
                    print(json.dumps({'done':completed,'total':plan['logical_results'],'seed':seed,'data':data_seed,'mode':mode,
                                      'on_time':result['delivery']['on_time_rate'],'ttc':result['delivery']['weighted_tardiness_minutes']},ensure_ascii=False),flush=True)
            if any(not torch.equal(weights[k],v) for k,v in model.state_dict().items()):raise RuntimeError('Frozen model changed')
            if digest(spec['checkpoint'])!=spec['sha256']:raise RuntimeError('Saved model changed')
        all_rows=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((root/'results').glob('*.json'))]
        (root/'results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in all_rows),encoding='utf-8')
        atomic_json(root/'complete.json',{'logical_results':len(all_rows),'unique_schedules':len(cache),
                    'training_updates':0,'all_resource_valid':all(r['resource_valid'] for r in all_rows),
                    'original_replays':sum(r.get('original_score_reproduced',False) for r in all_rows),
                    'model_and_case_hashes_verified':True})
        atomic_json(root/'status.json',{'phase':'complete','completed':completed,'total':plan['logical_results']})
    except Exception:
        (root/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        atomic_json(root/'status.json',{'phase':'failed','completed':completed,'total':plan['logical_results']})
        raise


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('source_run');p.add_argument('run_dir')
    p=sub.add_parser('run');p.add_argument('run_dir')
    args=parser.parse_args()
    if args.command=='prepare':prepare(args.source_run,args.run_dir)
    else:run(args.run_dir)


if __name__=='__main__':main()
