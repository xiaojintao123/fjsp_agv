"""Reproduce one full-scale reference schedule and retain its complete ledger."""
from pathlib import Path
import json
from .factory_instance import build_bundle,downstream_work,order_ttc
from .worker_scenarios import make_scenario
from .worker_environment import WorkerScenarioEnv,check_worker_schedule
from .worker_pilot import task_priority,rule_crew


if __name__=='__main__':
    bundle,calendar,data=build_bundle(r'C:\Users\15971\Desktop\模板.xlsx')
    scenario=make_scenario(bundle,'S3',9300,21)
    env=WorkerScenarioEnv(**scenario['instance'])
    ranks=downstream_work(scenario['instance']['operations'],scenario['instance']['edges'])
    while not env.done:
        env.advance()
        if env.done:break
        oid=task_priority(env,ranks)
        env.start(oid,rule_crew(env,oid,'earliest_finish'))
        env.advance()
    audit=check_worker_schedule(env)
    misses=[]
    for oid,o in env.operations.items():
        if o.get('due') is not None and env.finish_times.get(oid,0)>o['due']+1e-7:
            misses.append({'operation':oid,'completion_minutes':env.finish_times[oid],'due_minutes':o['due'],
                           'completion_date':calendar.wall(env.finish_times[oid],finish=True).isoformat(),
                           'lateness_workdays':(env.finish_times[oid]-o['due'])/480})
    milestones=[]
    for m in data['milestones']:
        ts=sorted(r['end'] for r in env.records if r['operation']==m['operation'])
        at=ts[m['quantity']-1]
        milestones.append({**m,'completion_minutes':at,'completion_date':calendar.wall(at,finish=True).isoformat(),
                           'met':at<=calendar.productive(m['due'])+1e-7})
    result={'scope':'Repeated full-scale reference, not an additional training or independent test instance',
            'audit':audit,'full_operation_deadline_misses':misses,'quantity_milestones':milestones,
            'orders':order_ttc(env.records,bundle['orders']),'schedule':env.records,
            'attendance_assumption':'All listed internal employees attend unless on planned absence; waiting staff count toward the floor.'}
    out=Path('experiments/worker_extension_pilot_20261123_r2/full_scale_reference_ledger.json')
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('orders','schedule')},ensure_ascii=False,indent=2))
