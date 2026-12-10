"""Observational availability audit; never changes physical transitions/actions."""
from collections import Counter
from fractions import Fraction
from .order_environment import OrderDeliveryEnv


def feasible_crew_witness(env,oid):
    """Find a feasible crew by duration thresholds, without using representatives.

    Current data have one fixed team/worker and universal external substitutes.
    At any threshold, fill internal skill counts first, then unavoidable external
    deficits. Validate the resulting crew with the unchanged feasibility test.
    This witness is diagnostic only and is never executed by the actor.
    """
    op=env.operations[oid]
    free=[w for w in env.workers if w not in env.busy_workers]
    thresholds=sorted({env.workers[w].get('duration_factor',1.) for w in free})
    for factor in thresholds:
        end=env.t+op['cycle_minutes']*factor
        if end>(env.day+1)*env.day_minutes+1e-8 or end>env.horizon+1e-8:continue
        eligible=[w for w in free if env.workers[w].get('duration_factor',1.)<=factor and env._available(w,env.t,end)]
        selected=[];deficits=0
        for team,n in op['crews'].items():
            internal=sorted(w for w in eligible if not env.workers[w].get('external') and env.workers[w].get('team')==team)
            selected.extend(internal[:n]);deficits+=max(0,n-len(internal))
        if deficits>env.remaining_external_capacity(oid):continue
        external=sorted((w for w in eligible if env.workers[w].get('external') and env.workers[w].get('universal_substitute')),
                        key=lambda w:(w not in env.external_daily[env.day],w))
        selected.extend(external[:deficits])
        if len(selected)!=sum(op['crews'].values()):continue
        crew=tuple(sorted(selected))
        if env._crew_feasible(oid,crew):return crew
    return None


class ObservedOrderEnv(OrderDeliveryEnv):
    def __init__(self,*args,observe=True,**kwargs):
        self._audit_enabled=False;self._observing=False;self._audit_token=None
        self.intervals=[];self.coverage_gaps=[];self._last_snapshot=None
        super().__init__(*args,**kwargs)
        self._audit_enabled=observe

    def snapshot(self,ready):
        if not self._audit_enabled or self._observing:return
        token=(self.t,len(self.records),self.serial,len(self.events),len(self.busy_workers))
        if token==self._audit_token:return
        self._observing=True
        try:
            pending=[k for k in self.order_lots.get('N02',[]) if self.committed[k]<self.operations[k]['quantity']]
            unfinished=any(self.completed[k]<self.operations[k]['quantity'] for k in self.order_lots.get('N02',[]))
            blockers=Counter();frontier=[];coverage=0
            for oid in pending:
                o=self.operations[oid]
                prereq=all((self.stock[parent] if kind=='consume' else Fraction(self.completed[parent])-Fraction(self.committed[oid])*ratio)>=ratio
                           for parent,ratio,kind in self.edges[oid])
                if not prereq:continue
                frontier.append(oid);fid=o['family'];tags=[]
                if self.t+1e-8<o.get('release',0):tags.append('release')
                if self.daily_started[(self.day,oid)]>=o['daily_cap'] or self.family_daily[(self.day,fid)]>=o['daily_cap']:tags.append('daily_cap')
                if self.active[oid]>=self.max_parallel or self.family_active[fid]>=self.max_parallel:tags.append('parallel')
                if any(self.materials.get(k,0)<v for k,v in self._material_need(oid).items()):tags.append('material')
                if any(self.equipment_used[k]+v>self.equipment.get(k,0) for k,v in o['equipment'].items()):tags.append('equipment')
                # The engine has already tested crews for structurally ready
                # tasks. Do not enumerate hypothetical crews for tasks blocked
                # by release, material, equipment or daily caps.
                if not tags:
                    options=self.crew_options(oid)
                    if not options:
                        tags.append('crew_or_shift')
                        witness=feasible_crew_witness(self,oid)
                        if witness is not None:
                            coverage+=1
                            if len(self.coverage_gaps)<20:self.coverage_gaps.append({'time':self.t,'task':oid,'witness':list(witness)})
                blockers.update(tags)
            absent=[w for w in self.workers if not self._available(w,self.t,self.t+1e-6)]
            snapshot={'time':self.t,'ready_count':len(ready),'n02_ready_count':sum(self.operations[k]['order_id']=='N02' for k in ready),
                      'n02_unfinished':unfinished,'n02_active':sum(self.active[k] for k in self.order_lots.get('N02',[])),
                      'n02_frontier_count':len(frontier),'frontier_blockers':dict(blockers),
                      'busy_workers':len(self.busy_workers),'absent_workers':absent,
                      'absent_by_team':dict(Counter(self.workers[w].get('team','external') for w in absent)),
                      'unrepresented_feasible_crew_count':coverage}
            if self._last_snapshot is not None and self.t>self._last_snapshot['time']:
                self.intervals.append({**self._last_snapshot,'end':self.t,'minutes':self.t-self._last_snapshot['time']})
            self._last_snapshot=snapshot;self._audit_token=token
        finally:self._observing=False

    def ready(self):
        ids=super().ready();self.snapshot(ids);return ids

    def advance(self):
        result=super().advance();self.snapshot(super().ready() if not self.done else [])
        return result

    def wait(self):
        self.snapshot(super().ready());result=super().wait();self.snapshot(super().ready() if not self.done else [])
        return result


def interval_summary(env):
    blocked=[r for r in env.intervals if r['n02_unfinished'] and r['n02_ready_count']==0]
    return {'observed_minutes':sum(r['minutes'] for r in env.intervals),
            'n02_no_ready_minutes':sum(r['minutes'] for r in blocked),
            'n02_no_ready_while_absence_active_minutes':sum(r['minutes'] for r in blocked if r['absent_workers']),
            'n02_frontier_blocker_associated_minutes':{tag:sum(r['minutes'] for r in blocked if r['frontier_blockers'].get(tag,0))
                                                     for tag in ('release','daily_cap','parallel','material','equipment','crew_or_shift')},
            'unrepresented_feasible_crew_observations':sum(r['unrepresented_feasible_crew_count'] for r in env.intervals),
            'coverage_gap_examples':env.coverage_gaps,
            'interpretation':'Blocker-associated times overlap and can include N02 processing; not additive causal TTC contributions'}
