"""Constructive, declared simulation data for delivery-first joint training."""
from copy import deepcopy
from pathlib import Path
import json
import random

from .worker_scenarios import make_scenario
from .order_environment import OrderDeliveryEnv,WAIT,audit_order_schedule
from .delivery_objective import score_deliveries


def choose_reference(env,rule='normal_first'):
    ready=env.ready()
    if rule=='normal_first':
        normal=[k for k in ready if not env.specs[env.operations[k]['order_id']].get('new_urgent',False)]
        normals_incomplete=any(env.completed[k]<o['quantity'] and not env.specs[o['order_id']].get('new_urgent',False)
                               for k,o in env.operations.items())
        if normals_incomplete and not normal and env.can_wait():return WAIT,()
        available=normal if normals_incomplete and normal else ready
        oid=min(available,key=lambda k:(env.specs[env.operations[k]['order_id']]['release_minutes'],
                                      env.operations[k]['order_id'],env.operations[k]['family']))
    elif rule=='edd':
        oid=min(ready,key=lambda k:(env.specs[env.operations[k]['order_id']]['due_minutes'],
                                    env.operations[k]['order_id'],env.operations[k]['family']))
    elif rule=='rush_first':
        oid=min(ready,key=lambda k:(not(env.specs[env.operations[k]['order_id']]['urgent'] and
                                       env.specs[env.operations[k]['order_id']]['expedite_request_minutes']<=env.t),
                                    env.specs[env.operations[k]['order_id']]['due_minutes'],k))
    else:raise ValueError(rule)
    options=env.crew_options(oid)
    crew=min(options,key=lambda c:(env.processing_duration(oid,c),sum(env.worker_load[w] for w in c),c))
    return oid,crew


def reference_rollout(instance,orders,rule='normal_first'):
    env=OrderDeliveryEnv(instance,orders)
    decisions=0
    while not env.done:
        env.advance()
        if env.done:break
        oid,crew=choose_reference(env,rule)
        if oid==WAIT:env.wait()
        else:env.start(oid,crew)
        decisions+=1
        if decisions>50000:raise RuntimeError('Reference decision limit')
    audit=audit_order_schedule(env)
    if not audit['valid']:raise RuntimeError(audit['errors'])
    return env,score_deliveries(orders,env.receipts,env.t)


def make_delivery_case(bundle,seed,scenario='S3'):
    rng=random.Random(seed)
    profile=make_scenario(bundle,scenario,seed,demand_base=1)
    instance=profile['instance'];horizon=instance['horizon'];day=instance['day_minutes']
    normal=[{'id':f'N{i+1:02d}','quantity':1,'release_minutes':0.0,'due_minutes':horizon,
             'urgent':False,'tardiness_weight':1.0} for i in range(2)]
    reference,score=reference_rollout(instance,normal)
    completion={r['id']:r['completion_minutes'] for r in score['orders']}
    slack=rng.choice((.25,.5,1.0))*day
    for o in normal:o['due_minutes']=completion[o['id']]+slack
    # Existing-order expedite is announced after release; it does not replace
    # its existing promise. No future order/announcement enters observations.
    normal[0].update({'urgent':True,'expedite_request_minutes':round(reference.t*rng.choice((.15,.3)),6)})
    arrival=round(reference.t*rng.choice((.2,.4,.6)),6)
    inserted={'id':'U01','quantity':1,'release_minutes':arrival,'due_minutes':horizon,
              'urgent':True,'expedite_request_minutes':arrival,'tardiness_weight':1.0,'new_urgent':True}
    orders=normal+[inserted]
    witness,witness_score=reference_rollout(instance,orders)
    urgent_finish=next(r['completion_minutes'] for r in witness_score['orders'] if r['id']=='U01')
    inserted['due_minutes']=urgent_finish+day
    check=score_deliveries(orders,witness.receipts,witness.t)
    if check['deadline_violation_count'] or not check['all_registered_orders_complete']:
        raise RuntimeError('Constructive feasibility witness failed; do not train on silently infeasible promises')
    return {'data_seed':seed,'synthetic':True,'scenario':scenario,'instance':instance,'orders':orders,
            'source':bundle['source'],'reference_order_completion':completion,
            'feasible_witness':{'rule':'normal_first','score':check,'resource_audit':audit_order_schedule(witness)},
            'assumptions':{
              'scope':'One factory, processing/equipment/material/workforce; no AGV/geography/energy/variant routing',
              'route':'Each order unit uses all 165 template operations and integer template quantity multipliers',
              'precedence':'Non-consuming normalized progress ratios, not measured BOM consumption',
              'acceptance':'GX165 waits for all source route sinks; receipts retain actual order and unit IDs',
              'due_dates':'Synthetic: regular promises from normal-only reference plus predeclared slack; new urgent promise from constructive witness plus one workday',
              'urgency':'Existing-order expedite and one dynamic urgent arrival; no ordinary promise may be silently shifted',
              'source_operation_dates':'Retained as source diagnostics, not reinterpreted as per-order promises',
              'worker_profiles':profile['assumptions']['efficiency'],
              'safety_stock':'Source safety-stock percentage is not subtracted as a hard production reserve in this simulation',
              'attendance':'Listed internal staff attend except planned absence; standby counts toward the floor'}}


def load_or_build_case(bundle,root,seed,scenario='S3'):
    target=Path(root)/f'case_{scenario}_{seed}.json'
    if target.exists():return json.loads(target.read_text(encoding='utf-8'))
    result=make_delivery_case(bundle,seed,scenario)
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_suffix('.tmp')
    temp.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(target)
    return result
