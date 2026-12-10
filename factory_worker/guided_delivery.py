"""Evaluation-only EDD order eligibility plus an independent WAIT gate.

The frozen task actor still ranks feasible operations within the earliest-due
order(s), and the frozen worker actor is conditioned on the executed task.
"""
from .diagnose_delivery import choose,fastest
from .order_environment import WAIT


def choose_guided(env,model,mode):
    if mode[0]!='G':return choose(env,model,mode)
    import torch
    ids=env.action_ids();nonwait=[i for i,k in enumerate(ids) if k!=WAIT]
    if not nonwait:raise ValueError('Advance until a feasible task exists')
    due=lambda i:env.specs[env.operations[ids[i]]['order_id']]['due_minutes']
    earliest=min(due(i) for i in nonwait)
    eligible=[i for i in nonwait if due(i)==earliest]
    edd=min(nonwait,key=lambda i:(due(i),env.operations[ids[i]]['order_id'],env.operations[ids[i]]['family']))
    gf=env.global_features();tf=env.task_features(ids)
    g=torch.tensor(gf,dtype=torch.float32);t=torch.tensor(tf,dtype=torch.float32)
    td=model._distributions(g,t,None)
    original_index=int(td.logits.argmax());rank=max(nonwait,key=lambda i:float(td.logits[i]))
    guided_index=max(eligible,key=lambda i:float(td.logits[i]))
    original_wait=ids[original_index]==WAIT
    take_wait=mode[1]=='P' and original_wait
    ti=original_index if take_wait else guided_index;oid=ids[ti]
    entry={'time':env.t,'ready_tasks':len(nonwait),'observed_ready_orders':sorted({env.operations[ids[i]]['order_id'] for i in nonwait}),
           'learned_rank':ids[rank],'edd_task':ids[edd],
           'learned_rank_order':env.operations[ids[rank]]['order_id'],'edd_order':env.operations[ids[edd]]['order_id'],
           'original_wait_gate':original_wait,'executed_wait':take_wait,'task':oid,'busy_workers':len(env.busy_workers),
           'guided_eligible_tasks':len(eligible),'guide_changes_learned_task':ids[guided_index]!=ids[rank],
           'guided_differs_from_full_edd':ids[guided_index]!=ids[edd]}
    if oid==WAIT:return oid,(),entry
    options=env.crew_options_for_action(oid);cf=env.crew_features_for_action(oid,options)
    _,cd=model._distributions(g,t,torch.tensor(cf,dtype=torch.float32),ti)
    crew=options[int(cd.logits.argmax())];fast=fastest(env,oid,options)
    op=env.operations[oid];order=env.specs[op['order_id']]
    duration=env.processing_duration(oid,crew);minimum=env.processing_duration(oid,fast)
    entry.update(order=op['order_id'],family=op['family'],crew=list(crew),crew_options=len(options),
                 duration=duration,fastest_duration=minimum,duration_excess=max(0.0,duration-minimum),same_fastest_crew=crew==fast,
                 earliest_due_bypassed=due(ti)>earliest+1e-8,chosen_due=due(ti),earliest_ready_due=earliest,
                 observed_urgent=bool(order['urgent'] and order['expedite_request_minutes']<=env.t))
    return oid,crew,entry


def worker_intervention(scope):
    """Replace crews only for the declared order or required team; others react."""
    def select(env,model,mode):
        oid,crew,entry=choose(env,model,'EWP')
        op=env.operations[oid]
        active=scope=='all' or scope==f"order:{op['order_id']}" or any(scope==f'team:{team}' for team in op['crews'])
        if active:
            crew=fastest(env,oid,env.crew_options(oid));duration=env.processing_duration(oid,crew)
            entry.update(crew=list(crew),duration=duration,duration_excess=max(0.0,duration-entry['fastest_duration']),same_fastest_crew=True)
        entry['worker_intervention']=scope;entry['crew_override_applied']=active
        return oid,crew,entry
    return select
