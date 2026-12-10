"""Worker heterogeneity extension. The original homogeneous environment stays usable."""
from collections import defaultdict
from fractions import Fraction
import math
from .environment import UnitFlowEnv,check_schedule,work_segments


class WorkerScenarioEnv(UnitFlowEnv):
    CREW_DIM=12
    GLOBAL_DIM=14

    def __init__(self,*args,**kwargs):
        self._cache_token=None
        self._crew_cache={};self._ready_cache=None
        super().__init__(*args,**kwargs)
        self.role_workers=defaultdict(list)
        self.external_ids=[]
        self.availability_times=set()
        for wid,w in self.workers.items():
            factor=w.get("duration_factor",1.0)
            if not math.isfinite(factor) or factor<=0:raise ValueError("Invalid worker duration factor")
            if w.get("external"):self.external_ids.append(wid)
            else:self.role_workers[w["team"]].append(wid)
            for a,b in w.get("unavailable",[]):
                if a<0 or b<=a:raise ValueError("Invalid absence interval")
                self.availability_times.update((a,b))
        self.availability_times=sorted(self.availability_times)

    def reset(self):
        self._cache_token=None;self._crew_cache={};self._ready_cache=None
        return super().reset()

    def _cache(self):
        token=(self.t,len(self.records),self.serial,len(self.events),len(self.busy_workers))
        if token!=self._cache_token:
            self._cache_token=token;self._crew_cache={};self._ready_cache=None

    def processing_duration(self,oid,crew):
        return self.operations[oid]["cycle_minutes"]*max(self.workers[w].get("duration_factor",1.0) for w in crew)

    def next_availability_change(self):
        return next((t for t in self.availability_times if t>self.t+1e-8),math.inf)

    def _available(self,w,start,end):
        return not any(start<b-1e-8 and end>a+1e-8 for a,b in self.workers[w].get("unavailable",[]))

    def _crew_feasible(self,oid,selected):
        if not super()._crew_feasible(oid,selected):return False
        pt=self.processing_duration(oid,selected)
        end=self.t+pt
        if end>(self.day+1)*self.day_minutes+1e-8 or end>self.horizon+1e-8:return False
        return all(self._available(w,self.t,end) for w in selected)

    def structurally_ready(self,oid):
        # Duration is checked on the actual selected crew, rather than on an
        # average or a future unobserved processing time.
        o=self.operations[oid]
        if self.committed[oid]>=o["quantity"] or self.active[oid]>=self.max_parallel:return False
        if self.t+1e-8<o.get("release",0) or self.daily_started[(self.day,oid)]>=o["daily_cap"]:return False
        for parent,ratio,kind in self.edges[oid]:
            available=self.stock[parent] if kind=="consume" else Fraction(self.completed[parent])-Fraction(self.committed[oid])*ratio
            if available<ratio:return False
        if any(self.materials.get(k,0)<v for k,v in self._material_need(oid).items()):return False
        if any(self.equipment_used[k]+v>self.equipment.get(k,0) for k,v in o["equipment"].items()):return False
        return True

    def crew_options(self,oid):
        self._cache();o=self.operations[oid]
        cap=self.remaining_external_capacity(oid)
        key=(tuple(sorted(o["crews"].items())),o["cycle_minutes"],cap)
        if key in self._crew_cache:return self._crew_cache[key]
        choices=[]
        available=lambda w:w not in self.busy_workers and self._available(w,self.t,self.t+1e-6)
        for preference in ("fast","load","slow","availability","external"):
            def order(w):
                factor=self.workers[w].get("duration_factor",1.0)
                if preference=="fast" or preference=="external":return (factor,self.worker_load[w],w)
                if preference=="slow":return (-factor,self.worker_load[w],w)
                if preference=="load":return (self.worker_load[w],factor,w)
                until=min((a-self.t for a,b in self.workers[w].get("unavailable",[]) if a>=self.t),default=self.horizon)
                return (until,factor,self.worker_load[w],w)
            internal={team:sorted([w for w in self.role_workers.get(team,[]) if available(w)],key=order) for team in o["crews"]}
            external=sorted([w for w in self.external_ids if available(w) and self.workers[w].get("universal_substitute")],
                            key=lambda w:(w not in self.external_daily[self.day],order(w)))
            remaining=dict(o["crews"]);selected=[];ext_used=0
            for team,n in list(remaining.items()):
                deficit=max(0,n-len(internal[team]))
                if deficit>len(external):break
                selected.extend(external[:deficit]);del external[:deficit]
                ext_used+=deficit;remaining[team]-=deficit
            else:
                for team,n in remaining.items():
                    ext=min(n,len(external),max(0,cap-ext_used)) if preference=="external" else 0
                    selected.extend(external[:ext]);del external[:ext];ext_used+=ext
                    selected.extend(internal[team][:n-ext])
                selected=tuple(sorted(selected))
                if self._crew_feasible(oid,selected) and selected not in choices:choices.append(selected)
        self._crew_cache[key]=choices
        return choices

    def ready(self):
        self._cache()
        if self._ready_cache is None:
            self._ready_cache=[k for k in sorted(self.operations) if self.structurally_ready(k) and self.crew_options(k)]
        return list(self._ready_cache)

    def crew_features(self,oid,choices):
        rows=[]
        for crew in choices:
            factors=[self.workers[w].get("duration_factor",1.0) for w in crew]
            loads=[self.worker_load[w]/self.horizon for w in crew]
            absence=min((a-self.t for w in crew for a,b in self.workers[w].get("unavailable",[]) if a>=self.t),default=self.horizon)
            duration=self.processing_duration(oid,crew)
            rows.append([len(crew)/10,sum(bool(self.workers[w].get("external")) for w in crew)/len(crew),
                         max(factors)/2,sum(factors)/len(factors)/2,min(factors)/2,
                         sum(loads)/len(loads),max(loads),max(loads)-min(loads),
                         duration/self.day_minutes,min(1,absence/self.day_minutes),
                         len(self.busy_workers)/len(self.workers),
                         (self.day_minutes-self.t%self.day_minutes-duration)/self.day_minutes])
        return rows

    def global_features(self):
        base=super().global_features()
        available=[w for w in self.workers if w not in self.busy_workers and self._available(w,self.t,self.t+1e-6)]
        factors=[self.workers[w].get("duration_factor",1.0) for w in available]
        return base+[len(available)/len(self.workers),min(factors,default=1)/2,
                     max(factors,default=1)/2,sum(factors)/max(1,len(factors))/2]


def check_worker_schedule(env):
    result=check_schedule(env)
    extra=[]
    for r in env.records:
        if any(not env._available(w,s["start"],s["end"]) for s in work_segments(r) for w in s["workers"]):
            extra.append("planned absence overlap")
    result["errors"]=sorted(set(result["errors"]+extra))
    result["valid"]=not result["errors"]
    return result

