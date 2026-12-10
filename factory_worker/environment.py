"""Event-driven, unit-flow assembly scheduler with atomic crew reservation.

Time is measured in productive minutes. Calendar gaps are accounted for by
WorkCalendar, rather than being treated as working or paid processing time.
No AGV, worker speed difference or routing freedom is invented from pool data.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, time, timedelta
from fractions import Fraction
import heapq
import math


class DefinitionRequired(ValueError):
    pass


class InfeasibleSchedule(RuntimeError):
    pass


class WorkCalendar:
    def __init__(self, start, end, shift="09:00-17:00", holidays=(), overtime=()):
        first, last = datetime.fromisoformat(start).date(), datetime.fromisoformat(end).date()
        a, b = (time.fromisoformat(s) for s in shift.split("-"))
        self.minutes = (datetime.combine(first,b)-datetime.combine(first,a)).total_seconds()/60
        if self.minutes <= 0:
            raise DefinitionRequired("Only same-day positive shifts are supported")
        holiday = set(holidays)
        overtime = set(overtime)
        self.days=[]
        while first <= last:
            label=first.isoformat()
            if label in overtime or (first.weekday()<5 and label not in holiday):
                self.days.append(datetime.combine(first,a))
            first+=timedelta(days=1)
        if not self.days:
            raise DefinitionRequired("Empty work calendar")
        self.horizon=len(self.days)*self.minutes

    def wall(self, productive, finish=False):
        if productive < -1e-8 or productive > self.horizon+1e-8:
            raise InfeasibleSchedule("Time outside supplied planning horizon")
        if finish and productive>0 and abs(productive/self.minutes-round(productive/self.minutes))<1e-8:
            i=int(round(productive/self.minutes))-1
            return self.days[i]+timedelta(minutes=self.minutes)
        i=min(int(productive//self.minutes),len(self.days)-1)
        return self.days[i]+timedelta(minutes=productive-i*self.minutes)

    def productive(self, date, end_of_day=False):
        dt=datetime.fromisoformat(date)
        if end_of_day and dt.time()==time():
            dt+=timedelta(days=1)
        for i,day in enumerate(self.days):
            if dt<=day:
                return i*self.minutes
            if dt<day+timedelta(minutes=self.minutes):
                return i*self.minutes+(dt-day).total_seconds()/60
        return self.horizon


class UnitFlowEnv:
    """One action starts one product unit; output appears only at completion.

    Edges explicitly distinguish consumed BOM stock from non-consuming progress
    dependencies. All worker/team and equipment counts reserve atomically.
    """
    TASK_DIM=12
    CREW_DIM=8
    GLOBAL_DIM=10

    def __init__(self, operations, workers, equipment, edges=(), materials=None,
                 material_arrivals=(), day_minutes=480, horizon=480*260,
                 max_parallel=12, external_per_operation=None, external_daily_limit=0):
        self.operations={o["id"]:dict(o) for o in operations}
        self.workers={w["id"]:dict(w) for w in workers}
        if len(self.operations)!=len(operations) or len(self.workers)!=len(workers):
            raise DefinitionRequired("Operation and worker identifiers must be unique")
        for o in self.operations.values():
            if o["quantity"]<o.get("completed",0) or o["daily_cap"]<=0 or o["cycle_minutes"]<=0:
                raise DefinitionRequired("Invalid quantity, daily cap or processing time")
            if not o["crews"] or any(n<=0 for n in o["crews"].values()):
                raise DefinitionRequired("Crew requirements must be positive")
        self.equipment=dict(equipment)
        self.edges=defaultdict(list)
        for edge in edges:
            if edge["type"] not in ("consume","progress"):
                raise DefinitionRequired("Every edge needs consume/progress semantics")
            if edge["parent"] not in self.operations or edge["child"] not in self.operations:
                raise DefinitionRequired("Unknown operation in BOM edge")
            ratio=Fraction(str(edge["ratio"]))
            if ratio<=0:
                raise DefinitionRequired("BOM ratios must be positive")
            self.edges[edge["child"]].append((edge["parent"],ratio,edge["type"]))
        self.initial_materials={k:Fraction(str(v)) for k,v in (materials or {}).items()}
        self.arrivals=list(material_arrivals)
        self.day_minutes=float(day_minutes)
        self.horizon=float(horizon)
        self.max_parallel=int(max_parallel)
        self.external_cap=external_per_operation or {}
        self.external_daily_limit=int(external_daily_limit)
        visiting,visited=set(),set()
        def visit(oid):
            if oid in visiting:
                raise DefinitionRequired("Cyclic operation graph")
            if oid in visited:
                return
            visiting.add(oid)
            for p,_,_ in self.edges[oid]:
                visit(p)
            visiting.remove(oid);visited.add(oid)
        for oid in self.operations:
            visit(oid)
        self.reset()

    def reset(self):
        self.t=0.0
        self.completed={k:int(o.get("completed",0)) for k,o in self.operations.items()}
        self.committed=dict(self.completed)
        self.stock={k:Fraction(n) for k,n in self.completed.items()}
        self.materials=dict(self.initial_materials)
        self.started_materials={k for k,n in self.completed.items() if n>0}
        self.active=Counter()
        self.active_external=Counter()
        self.daily_started=Counter()
        self.busy_workers=set()
        self.equipment_used=Counter()
        self.worker_load=Counter()
        self.external_daily=defaultdict(set)
        self.events=[]
        self.serial=0
        self.records=[]
        self.external_minutes=0.0
        self.finish_times={}
        for at,material,amount in self.arrivals:
            self._event(float(at),"material",(material,Fraction(str(amount))))
        return self

    def _event(self,at,kind,value):
        self.serial+=1
        heapq.heappush(self.events,(at,self.serial,kind,value))

    @property
    def day(self):
        return int((self.t+1e-7)//self.day_minutes)

    @property
    def done(self):
        return all(self.completed[k]>=o["quantity"] for k,o in self.operations.items())

    def processing_duration(self,oid,crew):
        return self.operations[oid]["cycle_minutes"]

    def next_availability_change(self):
        return math.inf

    def remaining_external_capacity(self,oid):
        return max(0,self.external_cap.get(oid,0)-self.active_external[oid])

    def handle_event(self,kind,value):
        if kind=="material":
            k,n=value;self.materials[k]=self.materials.get(k,Fraction(0))+n
        elif kind=="finish":
            oid=value["operation"]
            self.completed[oid]+=1;self.stock[oid]+=1;self.active[oid]-=1
            self.active_external[oid]-=len(value["external_workers"])
            self.busy_workers.difference_update(value["workers"])
            self.equipment_used.subtract(value["equipment"])
            if self.completed[oid]>=self.operations[oid]["quantity"]:
                self.finish_times[oid]=self.t
        else:
            raise ValueError(f"Unknown event kind: {kind}")

    def _material_need(self,oid):
        o=self.operations[oid]
        if o.get("material_mode","once")=="once" and oid in self.started_materials:
            return {}
        return {k:Fraction(str(v)) for k,v in o.get("materials",{}).items()}

    def _crew_feasible(self,oid,selected):
        o=self.operations[oid]
        if len(set(selected))!=len(selected) or len(selected)!=sum(o["crews"].values()):
            return False
        if any(w not in self.workers or w in self.busy_workers for w in selected):
            return False
        internal=Counter(self.workers[w].get("team") for w in selected if not self.workers[w].get("external"))
        external=[w for w in selected if self.workers[w].get("external")]
        if any(n>o["crews"].get(team,0) for team,n in internal.items()):
            return False
        if sum(max(0,n-internal[team]) for team,n in o["crews"].items())!=len(external):
            return False
        # External staff are universal substitutes only when explicitly compiled
        # with that qualification; at most the declared daily roster can be used.
        if any(not self.workers[w].get("universal_substitute") for w in external):
            return False
        if len(external)+self.active_external[oid]>self.external_cap.get(oid,0):
            return False
        if len(self.external_daily[self.day]|set(external))>self.external_daily_limit:
            return False
        return True

    def crew_options(self,oid):
        """Representative crews exploit identical within-team proficiency.

        Low/high-load internal and external staffing preferences are public
        candidate rules. This is not exhaustive subset enumeration.
        """
        o=self.operations[oid]
        choices=[]
        for use_external in (False,True):
            for reverse in (False,True):
                remaining=dict(o["crews"])
                internal={team:sorted([w for w,d in self.workers.items()
                            if d.get("team")==team and not d.get("external") and w not in self.busy_workers],
                            key=lambda w:(self.worker_load[w],w),reverse=reverse) for team in remaining}
                externals=sorted([w for w,d in self.workers.items() if d.get("external") and
                                  d.get("universal_substitute") and w not in self.busy_workers],
                                 key=lambda w:(w not in self.external_daily[self.day],self.worker_load[w],w))
                selected=[]
                ext_used=0
                # First meet unavoidable skill deficits, preserving the flexible pool.
                for team,n in list(remaining.items()):
                    deficit=max(0,n-len(internal[team]))
                    if deficit>len(externals):
                        break
                    selected.extend(externals[:deficit]);del externals[:deficit]
                    remaining[team]-=deficit;ext_used+=deficit
                else:
                    for team,n in remaining.items():
                        take_ext=min(n,len(externals),max(0,self.external_cap.get(oid,0)-self.active_external[oid]-ext_used)) if use_external else 0
                        selected.extend(externals[:take_ext]);del externals[:take_ext];ext_used+=take_ext
                        selected.extend(internal[team][:n-take_ext])
                    selected=tuple(sorted(selected))
                    if self._crew_feasible(oid,selected) and selected not in choices:
                        choices.append(selected)
        return choices

    def structurally_ready(self,oid):
        o=self.operations[oid]
        if self.committed[oid]>=o["quantity"] or self.active[oid]>=self.max_parallel:
            return False
        if self.t+1e-8<o.get("release",0) or self.daily_started[(self.day,oid)]>=o["daily_cap"]:
            return False
        if o["cycle_minutes"]>self.day_minutes+1e-8:
            raise DefinitionRequired("Single unit longer than a shift needs an explicit preemption rule")
        if self.t+o["cycle_minutes"]>(self.day+1)*self.day_minutes+1e-8:
            return False
        if self.t+o["cycle_minutes"]>self.horizon+1e-8:
            return False
        for parent,ratio,kind in self.edges[oid]:
            available=self.stock[parent] if kind=="consume" else Fraction(self.completed[parent])-Fraction(self.committed[oid])*ratio
            if available<ratio:
                return False
        if any(self.materials.get(k,0)<v for k,v in self._material_need(oid).items()):
            return False
        if any(self.equipment_used[k]+v>self.equipment.get(k,0) for k,v in o["equipment"].items()):
            return False
        return True

    def ready(self):
        return [k for k in sorted(self.operations) if self.structurally_ready(k) and self.crew_options(k)]

    def start(self,oid,crew):
        if oid not in self.operations or not self.structurally_ready(oid) or not self._crew_feasible(oid,crew):
            raise InfeasibleSchedule("Invalid task/crew action; no resources were changed")
        o=self.operations[oid]
        for parent,ratio,kind in self.edges[oid]:
            if kind=="consume":
                self.stock[parent]-=ratio
        withdrawn=self._material_need(oid)
        for k,v in withdrawn.items():
            self.materials[k]-=v
        self.started_materials.add(oid)
        self.committed[oid]+=1
        self.daily_started[(self.day,oid)]+=1
        self.active[oid]+=1
        self.busy_workers.update(crew)
        self.equipment_used.update(o["equipment"])
        ext=[w for w in crew if self.workers[w].get("external")]
        self.active_external[oid]+=len(ext)
        self.external_daily[self.day].update(ext)
        pt=self.processing_duration(oid,crew)
        for w in crew:
            self.worker_load[w]+=pt
        self.external_minutes+=len(ext)*pt
        record={"operation":oid,"unit":self.committed[oid],"start":self.t,"end":self.t+pt,
                "workers":list(crew),"equipment":dict(o["equipment"]),"external_workers":ext,
                "day":self.day,"materials":{k:str(v) for k,v in withdrawn.items()}}
        self.records.append(record)
        self._event(self.t+pt,"finish",record)

    def advance(self):
        old=self.t
        while not self.done and not self.ready():
            next_day=(self.day+1)*self.day_minutes
            release=min((o.get("release",0) for o in self.operations.values() if o.get("release",0)>self.t+1e-8),default=math.inf)
            when=min(next_day,release,self.next_availability_change(),self.events[0][0] if self.events else math.inf)
            if when>self.horizon+1e-8 or self.t>=self.horizon-1e-8:
                raise InfeasibleSchedule("No feasible completion within supplied horizon")
            self.t=when
            # Never release a resource at an event that is still in the future.
            # Heterogeneous decimal durations can put distinct endpoints only
            # 1e-12 minutes apart; epsilon look-ahead made their records overlap.
            while self.events and self.events[0][0]<=self.t:
                _,_,kind,value=heapq.heappop(self.events)
                self.handle_event(kind,value)
        return self.t-old

    def task_features(self,oids):
        scale=max(1,self.horizon)
        result=[]
        for oid in oids:
            o=self.operations[oid]
            remaining=o["quantity"]-self.committed[oid]
            due=o.get("due")
            result.append([self.t/scale,remaining/max(1,o["quantity"]),o["cycle_minutes"]/self.day_minutes,
                           o["daily_cap"]/20,len(self.edges[oid])/20,len(self.crew_options(oid))/4,
                           sum(o["crews"].values())/10,sum(o["equipment"].values())/10,
                           ((due-self.t)/scale) if due is not None else 1,float(due is not None),
                           self.active[oid]/max(1,self.max_parallel),self.daily_started[(self.day,oid)]/max(1,o["daily_cap"])])
        return result

    def crew_features(self,oid,choices):
        result=[]
        for crew in choices:
            loads=[self.worker_load[w]/max(1,self.horizon) for w in crew]
            ext=sum(bool(self.workers[w].get("external")) for w in crew)
            result.append([len(crew)/10,ext/10,sum(loads)/len(loads),max(loads),min(loads),
                           (max(loads)-min(loads)),len(self.busy_workers)/max(1,len(self.workers)),
                           self.operations[oid]["cycle_minutes"]/self.day_minutes])
        return result

    def global_features(self):
        quantity=max(1,sum(o["quantity"] for o in self.operations.values()))
        return [self.t/max(1,self.horizon),sum(self.completed.values())/quantity,
                sum(self.committed.values())/quantity,len(self.busy_workers)/max(1,len(self.workers)),
                len(self.ready())/max(1,len(self.operations)),sum(self.active.values())/max(1,len(self.workers)),
                self.external_minutes/max(1,self.horizon*len(self.workers)),
                len(self.external_daily[self.day])/max(1,self.external_daily_limit),
                (self.t%self.day_minutes)/self.day_minutes,float(self.done)]


def work_segments(record):
    """One logical start normally has one continuous resource reservation."""
    return record.get("segments", (record,))


def check_schedule(env):
    """Independent sweep of the emitted schedule; does not trust live busy sets."""
    errors=[]
    daily=Counter();per_worker=defaultdict(list);resource_events=[];finishes=defaultdict(list)
    operation_events=[];external_rosters=defaultdict(set);material_events=[]
    for at,mid,n in env.arrivals:
        material_events.append((float(at),0,mid,Fraction(str(n))))
    for r in env.records:
        oid=r["operation"];o=env.operations[oid]
        daily[(r["day"],oid)]+=1;finishes[oid].append(r["end"])
        operation_events.extend([(r["start"],1,oid,1,0),(r["end"],0,oid,-1,0)])
        for mid,n in r.get("materials",{}).items():
            material_events.append((r["start"],1,mid,-Fraction(n)))
        segments=work_segments(r)
        if (not segments or segments[0]["start"]!=r["start"] or segments[-1]["end"]!=r["end"]
                or any(a["end"]>b["start"] for a,b in zip(segments,segments[1:]))):
            errors.append("invalid processing segment boundaries")
        full_duration=o["cycle_minutes"]
        completed_work=0.
        for segment in segments:
            start,end=segment["start"],segment["end"]
            duration=end-start
            workers=segment["workers"]
            external=segment["external_workers"]
            day=int((start+1e-7)//env.day_minutes)
            nominal=env.processing_duration(oid,workers)
            work=duration*full_duration/nominal
            completed_work+=work
            if "work" in segment and abs(work-segment["work"])>1e-7:
                errors.append("segment progress mismatch")
            if duration<0 or start+1e-8<o.get("release",0) or end>(day+1)*env.day_minutes+1e-8:
                errors.append("release or shift violation")
            internal=Counter(env.workers[w].get("team") for w in workers if not env.workers[w].get("external"))
            actual_external={w for w in workers if env.workers[w].get("external")}
            ext=len(actual_external)
            if set(external)!=actual_external or len(set(workers))!=sum(o["crews"].values()) or ext>env.external_cap.get(oid,0):
                errors.append("crew size/external limit")
            if any(internal[k]>o["crews"].get(k,0) for k in internal) or sum(o["crews"].values())-sum(internal.values())!=ext:
                errors.append("crew skill mismatch")
            if any(not env.workers[w].get("universal_substitute") for w in external):
                errors.append("external skill mismatch")
            external_rosters[day].update(external)
            if duration>0:
                operation_events.extend([(start,1,oid,0,ext),(end,0,oid,0,-ext)])
                for worker in workers:
                    per_worker[worker].append((start,end))
                for eid,n in o["equipment"].items():
                    resource_events.extend([(start,2,eid,n),(end,0,eid,-n)])
        if abs(completed_work-full_duration)>1e-7:
            errors.append("processing duration")
    for (day,oid),n in daily.items():
        if n>env.operations[oid]["daily_cap"]:
            errors.append(f"daily output exceeded {oid}")
    for w,intervals in per_worker.items():
        intervals.sort()
        if any(a[1]>b[0]+1e-8 for a,b in zip(intervals,intervals[1:])):
            errors.append(f"worker overlap {w}")
    if any(len(roster)>env.external_daily_limit for roster in external_rosters.values()):
        errors.append("external daily roster limit")
    active=Counter();ext_active=Counter()
    for _,_,oid,n,ext in sorted(operation_events):
        active[oid]+=n;ext_active[oid]+=ext
        if active[oid]>env.max_parallel or ext_active[oid]>env.external_cap.get(oid,0):
            errors.append("operation parallel/external limit")
    material_stock=dict(env.initial_materials)
    for _,_,mid,n in sorted(material_events):
        material_stock[mid]=material_stock.get(mid,Fraction(0))+n
        if material_stock[mid]<0:
            errors.append("material inventory overconsumption")
    for oid,o in env.operations.items():
        rows=sorted([r for r in env.records if r["operation"]==oid],key=lambda r:(r["start"],r["unit"]))
        for i,r in enumerate(rows):
            expected={} if o.get("material_mode","once")=="once" and (i>0 or o.get("completed",0)>0) else o.get("materials",{})
            if {k:Fraction(str(v)) for k,v in expected.items()}!={k:Fraction(v) for k,v in r.get("materials",{}).items()}:
                errors.append("material withdrawal mismatch")
    usage=Counter()
    capacities=dict(env.equipment)
    for outage in getattr(env,"outages",()):
        capacities[outage.resource]=env._source_instance["equipment"][outage.resource]
        resource_events.extend([(outage.start,1,outage.resource,-outage.units),
                                (outage.recovery,1,outage.resource,outage.units)])
    for _,kind,eid,n in sorted(resource_events):
        if kind==1:
            capacities[eid]+=n
        else:
            usage[eid]+=n
        if usage[eid]>capacities[eid] or usage[eid]<0:
            errors.append(f"equipment overuse {eid}")
    for r in env.records:
        for parent,ratio,kind in env.edges[r["operation"]]:
            if kind=="progress":
                available=env.operations[parent].get("completed",0)+sum(t<=r["start"]+1e-8 for t in finishes[parent])
                if Fraction(available)<r["unit"]*ratio:
                    errors.append("precedence progress violation")
    consumed=defaultdict(list)
    for r in env.records:
        for parent,ratio,kind in env.edges[r["operation"]]:
            if kind=="consume":
                consumed[parent].append((r["start"],ratio))
    for parent,withdrawals in consumed.items():
        total=Fraction(0)
        for t,n in sorted(withdrawals):
            total+=n
            made=env.operations[parent].get("completed",0)+sum(x<=t+1e-8 for x in finishes[parent])
            if total>made:
                errors.append("BOM inventory overconsumption")
    counts=Counter(r["operation"] for r in env.records)
    for oid,o in env.operations.items():
        if counts[oid]+o.get("completed",0)!=o["quantity"]:
            errors.append(f"incomplete quantity {oid}")
    return {"valid":not errors,"errors":sorted(set(errors)),"records":len(env.records),
            "makespan_productive_minutes":env.t,"external_person_minutes":env.external_minutes}

