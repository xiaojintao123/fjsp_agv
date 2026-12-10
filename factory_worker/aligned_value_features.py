"""Observable-only shadow-value inputs; original actor inputs never change."""
from copy import deepcopy


def extra_names(teams):
    return [f'{oid}.{k}' for oid in ('N01','N02','U01') for k in ('visible','urgent_now','due_days','nominal_unfinished_persondays','WIP_fraction','delivered_fraction')]+[f'{team}.{k}' for team in teams for k in ('nominal_load_persondays_per_worker','free_fraction','known_absence_next_day_fraction')]


def features(env,teams):
    # Iterate ONLY released operations/orders. No future event queue or outcome.
    day=env.day_minutes;labor={team:0. for team in teams};order_labor={};wip={};totals={}
    for oid,op in env.operations.items():
        order=op['order_id'];remaining=op['quantity']-env.completed[oid]
        person=remaining*op['cycle_minutes']*sum(op['crews'].values())
        order_labor[order]=order_labor.get(order,0.)+person
        wip[order]=wip.get(order,0.)+env.committed[oid]-env.completed[oid]
        totals[order]=totals.get(order,0.)+op['quantity']
        for team,n in op['crews'].items():labor[team]+=remaining*op['cycle_minutes']*n
    extra=[]
    for oid in ('N01','N02','U01'):
        if oid not in env.released_ids:extra.extend([0.]*6);continue
        o=env.specs[oid];urgent=bool(o['urgent'] and o['expedite_request_minutes']<=env.t)
        due=o['rush_due_minutes'] if urgent and o.get('rush_due_minutes') is not None else o['due_minutes']
        delivered=sum(r['quantity'] for r in env.receipts if r['order_id']==oid)
        extra.extend([1.,float(urgent),max(-20.,min(20.,(due-env.t)/day)),order_labor.get(oid,0.)/day,
                      wip.get(oid,0.)/max(1.,totals.get(oid,1.)),delivered/o['quantity']])
    for team in teams:
        workers=[wid for wid,w in env.workers.items() if not w.get('external') and w['team']==team]
        n=max(1,len(workers));free=sum(w not in env.busy_workers and env._available(w,env.t,env.t+1e-6) for w in workers)
        absent=sum(max(0.,min(b,env.t+day)-max(a,env.t)) for w in workers for a,b in env.workers[w].get('unavailable',[]))
        extra.extend([labor[team]/(day*n),free/n,absent/(day*n)])
    return list(env.global_features()),extra


def future_blindness_check(env,teams):
    before=features(env,teams);other=deepcopy(env);count=0
    for oid,o in other.specs.items():
        if oid not in other.released_ids:
            o['quantity']+=7;o['due_minutes']+=12345.;o['release_minutes']=max(o['release_minutes'],other.t+1234.);count+=1
            if o['urgent']:o['expedite_request_minutes']=max(o['expedite_request_minutes'],o['release_minutes'])
    for o in other._original_orders:
        if o['id'] not in other.released_ids:
            o['quantity']+=7;o['due_minutes']+=12345.;o['release_minutes']=max(o['release_minutes'],other.t+1234.)
            if o.get('urgent'):o['expedite_request_minutes']=max(o.get('expedite_request_minutes',o['release_minutes']),o['release_minutes'])
    if features(other,teams)!=before:raise RuntimeError('Future unreleased information leaked into value features')
    return {'unreleased_order_records_perturbed':count,'features_identical':True}


def make_shadow(critic,nextra):
    import torch
    from torch import nn
    class ShadowValue(nn.Module):
        def __init__(self):
            super().__init__();self.base=deepcopy(critic);self.extra_weight=nn.Parameter(torch.zeros(64,nextra))
        def forward(self,g,e):
            x=self.base[0](g)
            if self.extra_weight.shape[1]:x=x+nn.functional.linear(e,self.extra_weight)
            for layer in list(self.base.children())[1:]:x=layer(x)
            return x.squeeze(-1)
    return ShadowValue()
