"""Order-labelled dynamic assembly progress model for delivery-first training.

Per-unit route quantities retain the template multipliers. Edges are explicitly
non-consuming normalized progress dependencies, not an inferred physical BOM.
Final acceptance waits for all required route sinks. Family output/crew limits
are shared across every order, so expanding identities does not multiply capacity.
"""
from collections import Counter,defaultdict
from copy import deepcopy
from fractions import Fraction
import heapq
import math

from .worker_environment import WorkerScenarioEnv,check_worker_schedule
from .environment import InfeasibleSchedule,work_segments
from .delivery_objective import validate_orders,visible_orders,score_deliveries

WAIT='__WAIT__'


class OrderDeliveryEnv(WorkerScenarioEnv):
    TASK_DIM=20
    GLOBAL_DIM=22
    CREW_DIM=12

    def __init__(self,template_instance,orders,terminal='GX165'):
        self._constructing=True
        self._source_instance=deepcopy(template_instance)
        self._original_orders=deepcopy(orders)
        self.specs=validate_orders(orders)
        self.terminal=terminal
        self.templates={o['id']:deepcopy(o) for o in template_instance['operations']}
        if terminal not in self.templates:raise ValueError('Missing terminal acceptance operation')
        self.template_edges=[(e['parent'],e['child']) for e in template_instance['edges']]
        parents={p for p,c in self.template_edges}
        self.added_sink_guards=[oid for oid in self.templates if oid not in parents and oid!=terminal]
        self.template_edges.extend((oid,terminal) for oid in self.added_sink_guards)
        self.released_ids=set();self.receipts=[];self._delivered_units=set()
        self.family_daily=Counter();self.family_active=Counter();self.family_external=Counter()
        self.order_lots=defaultdict(list);self.unit_lots=defaultdict(list)
        initial=[];initial_edges=[]
        for oid,o in self.specs.items():
            if o['release_minutes']==0:
                op,edges=self._expand(o);initial.extend(op);initial_edges.extend(edges);self.released_ids.add(oid)
        if not initial:raise ValueError('At least one initially released order is required in this stage')
        settings=deepcopy(template_instance)
        settings['operations']=initial;settings['edges']=initial_edges
        settings['external_per_operation']={o['id']:o['external_cap'] for o in initial}
        super().__init__(**settings)
        for oid,o in self.specs.items():
            if o['release_minutes']>0:self._event(o['release_minutes'],'order_release',oid)
            if o['urgent'] and o['expedite_request_minutes']>o['release_minutes']:
                self._event(o['expedite_request_minutes'],'expedite',oid)
        self._constructing=False

    def reset(self):
        if getattr(self,'_constructing',False):return super().reset()
        self.__init__(self._source_instance,self._original_orders,self.terminal)
        return self

    def _expand(self,order):
        operations=[];edges=[]
        for unit in range(1,order['quantity']+1):
            uid=f"{order['id']}/u{unit}"
            lot_ids={fid:f'{uid}/{fid}' for fid in self.templates}
            for fid,template in self.templates.items():
                o=deepcopy(template)
                if o.get('completed',0):raise ValueError('This generated study starts empty; WIP needs explicit order attribution')
                o.update({'id':lot_ids[fid],'family':fid,'order_id':order['id'],'product_unit_id':uid,
                          'release':max(order['release_minutes'],o.get('release',0)),
                          'source_operation_due':o.get('due'),'due':order['due_minutes'],
                          'external_cap':self._source_instance.get('external_per_operation',{}).get(fid,0)})
                operations.append(o);self.order_lots[order['id']].append(o['id']);self.unit_lots[uid].append(o['id'])
            for p,c in self.template_edges:
                ratio=Fraction(self.templates[p]['quantity'],self.templates[c]['quantity'])
                edges.append({'parent':lot_ids[p],'child':lot_ids[c],'ratio':str(ratio),'type':'progress'})
        return operations,edges

    @property
    def done(self):
        return len(self.released_ids)==len(self.specs) and all(self.completed[k]>=o['quantity'] for k,o in self.operations.items())

    def remaining_external_capacity(self,oid):
        fid=self.operations[oid]['family']
        return max(0,self.external_cap.get(oid,0)-self.family_external[fid])

    def _crew_feasible(self,oid,selected):
        if not super()._crew_feasible(oid,selected):return False
        ext=sum(bool(self.workers[w].get('external')) for w in selected)
        return ext<=self.remaining_external_capacity(oid)

    def structurally_ready(self,oid):
        if not super().structurally_ready(oid):return False
        o=self.operations[oid];fid=o['family']
        return self.family_daily[(self.day,fid)]<o['daily_cap'] and self.family_active[fid]<self.max_parallel

    def start(self,oid,crew):
        super().start(oid,crew)
        o=self.operations[oid];fid=o['family'];record=self.records[-1]
        self.family_daily[(self.day,fid)]+=1;self.family_active[fid]+=1
        self.family_external[fid]+=len(record['external_workers'])
        record.update({'family':fid,'order_id':o['order_id'],'product_unit_id':o['product_unit_id']})

    def handle_event(self,kind,value):
        if kind=='order_release':
            order=self.specs[value]
            if value in self.released_ids:raise ValueError('Duplicate order release')
            operations,edges=self._expand(order)
            for o in operations:
                oid=o['id'];self.operations[oid]=o;self.completed[oid]=0;self.committed[oid]=0;self.stock[oid]=Fraction(0)
                self.external_cap[oid]=o['external_cap']
            for e in edges:self.edges[e['child']].append((e['parent'],Fraction(e['ratio']),'progress'))
            self.released_ids.add(value);self._cache_token=None
            return
        if kind=='expedite':
            self._cache_token=None
            return
        super().handle_event(kind,value)
        if kind=='finish':
            o=self.operations[value['operation']];fid=o['family']
            self.family_active[fid]-=1;self.family_external[fid]-=len(value['external_workers'])
            if self.completed[o['id']]==o['quantity']:
                self._on_lot_finished(o)

    def _on_lot_finished(self, operation):
        if operation['family']==self.terminal:self._accept_product(operation)

    def _accept_product(self, operation):
        uid=operation['product_unit_id']
        if any(self.completed[k]<self.operations[k]['quantity'] for k in self.unit_lots[uid]):
            raise InfeasibleSchedule('Acceptance attempted before the unit route completed')
        if uid in self._delivered_units:raise ValueError('Duplicate delivery')
        self._delivered_units.add(uid)
        self.receipts.append({'receipt_id':uid,'order_id':operation['order_id'],'time':self.t,'quantity':1})

    def can_wait(self):
        # Do not expose the existence of an unreleased order through a WAIT mask.
        return bool(self.busy_workers) or self.next_availability_change()<math.inf

    def wait(self):
        if not self.can_wait():raise ValueError('No observable event to wait for')
        old=self.t
        when=min((self.day+1)*self.day_minutes,self.next_availability_change(),self.events[0][0] if self.events else math.inf)
        if when>self.horizon or self.t>=self.horizon:raise InfeasibleSchedule('Horizon exhausted')
        self.t=when
        while self.events and self.events[0][0]<=self.t:
            _,_,kind,value=heapq.heappop(self.events);self.handle_event(kind,value)
        self._cache_token=None
        return self.t-old

    def action_ids(self):
        result=self.ready()
        if self.can_wait() and not self.done:result.append(WAIT)
        return result

    def _order_features(self,oid):
        self._cache()
        if getattr(self,'_order_feature_token',None)!=self._cache_token:
            self._order_feature_token=self._cache_token;self._order_feature_cache={}
        if oid in self._order_feature_cache:return self._order_feature_cache[oid]
        o=self.specs[oid];urgent=o['urgent'] and o['expedite_request_minutes']<=self.t
        lots=self.order_lots[oid];remaining=sum(self.operations[k]['quantity']-self.completed[k] for k in lots)
        total=sum(self.operations[k]['quantity'] for k in lots)
        request=o['expedite_request_minutes'] if urgent else self.t
        result=[float(urgent),min(10,max(0,self.t-request)/self.day_minutes)/10,
                max(-10,min(10,(o['due_minutes']-self.t)/self.day_minutes))/10,
                remaining/max(1,total),sum(r['quantity'] for r in self.receipts if r['order_id']==oid)/o['quantity'],
                min(10,max(0,self.t-o['release_minutes'])/self.day_minutes)/10,
                o['quantity']/8,0.0]
        self._order_feature_cache[oid]=result
        return result

    def task_features(self,oids):
        result=[]
        for oid in oids:
            if oid==WAIT:result.append([0.0]*12+[0.0]*7+[1.0])
            else:
                base=super().task_features([oid])[0]
                o=self.operations[oid];fid=o['family']
                base[10]=self.family_active[fid]/max(1,self.max_parallel)
                base[11]=self.family_daily[(self.day,fid)]/max(1,o['daily_cap'])
                result.append(base+self._order_features(o['order_id']))
        return result

    def crew_options_for_action(self,oid):
        return [()] if oid==WAIT else self.crew_options(oid)

    def crew_features_for_action(self,oid,options):
        return [[0.0]*12] if oid==WAIT else self.crew_features(oid,options)

    def global_features(self):
        base=super().global_features()
        visible=visible_orders(self._original_orders,self.t)
        urgent=[o for o in visible if o['urgent']]
        score=score_deliveries(self._original_orders,self.receipts,self.t)
        remaining=sum(o['quantity']-self.completed[k] for k,o in self.operations.items())
        total=sum(o['quantity'] for o in self.operations.values())
        return base+[len(visible)/8,len(urgent)/8,
                     max(-10,min(10,min((o['due_minutes']-self.t for o in visible),default=self.horizon)/self.day_minutes))/10,
                     remaining/max(1,total),score['deadline_violation_count']/8,
                     len(self.receipts)/max(1,sum(o['quantity'] for o in visible)),
                     float(bool(urgent)),float(self.can_wait())]


def audit_order_schedule(env):
    result=check_worker_schedule(env);errors=list(result['errors'])
    daily=Counter();events=[];families=env.templates
    for r in env.records:
        fid=r['family'];daily[(r['day'],fid)]+=1
        events.extend([(r['start'],1,fid,1,0),(r['end'],0,fid,-1,0)])
        for segment in work_segments(r):
            if segment['end']>segment['start']:
                ext=len(segment['external_workers'])
                events.extend([(segment['start'],1,fid,0,ext),(segment['end'],0,fid,0,-ext)])
        if r['start']<env.specs[r['order_id']]['release_minutes']-1e-8:errors.append('Order executed before release')
    for (day,fid),n in daily.items():
        if n>families[fid]['daily_cap']:errors.append('Shared family daily cap exceeded')
    active=Counter();external=Counter()
    for _,_,fid,n,x in sorted(events):
        active[fid]+=n;external[fid]+=x
        if active[fid]>env.max_parallel:errors.append('Shared family parallel cap exceeded')
        if external[fid]>env._source_instance.get('external_per_operation',{}).get(fid,0):errors.append('Shared family external cap exceeded')
    for receipt in env.receipts:
        uid=receipt['receipt_id']
        for k in env.unit_lots[uid]:
            if env.finish_times.get(k,math.inf)>receipt['time']+1e-8:errors.append('Delivery before required route completion')
    if len(env.receipts)!=sum(o['quantity'] for o in env.specs.values()):errors.append('Incomplete explicit order deliveries')
    result['errors']=sorted(set(errors));result['valid']=not errors
    return result
