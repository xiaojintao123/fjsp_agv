"""Complete Table IV candidate/FCFS controls on paired, fixed instances.

These are protocol sensitivity results. The transferred v6 actor is never
reported as a freshly trained v7 actor. SP is never a correctness gate.
"""
from pathlib import Path
import os, json, argparse, time
os.environ['MAPPO_STRICT'] = '1'
import numpy as np
import config, train_mappo as tm, agent.state_action as sa
from paper_v7_protocol import configure, test_cases, QUEUE_MODES, ELIGIBILITY_MODES
from paper_v5_experiment import prepare, atomic
from compare_execution_v6 import AuditEnv, constant_policy, audited_pure_policy
from composite_pdr import generate_composite_pdrs
from _eval_kit import load_agents


def main(stage, shard, shards):
    stage=Path(stage); out=stage/'comparison'/f'shard_{shard}'; out.mkdir(parents=True,exist_ok=True)
    prepare(); tm.ShopEnv=AuditEnv
    old=stage.parent/'paper_execution_fix_20261029/results/nominal/seed_50/best'
    agents=load_agents(str(old))[0]
    items=[(ci,case,seed) for ci,case in enumerate(test_cases('nominal')) for seed in range(20001,20006)]
    items=[x for i,x in enumerate(items) if i%shards==shard]
    rows=[]; started=time.time()
    existing=out/'rows.json'
    if existing.exists(): rows=json.loads(existing.read_text(encoding='utf8'))['rows']
    done={(r['case_index'],r['seed'],r['queue_mode'],r['eligibility'],r['method']) for r in rows}
    expected=len(items)*64
    for ci,case,seed in items:
        fingerprint=None
        for queue in QUEUE_MODES:
            for eligibility in ELIGIBILITY_MODES:
                methods=[f'R{i}' for i in range(1,11)]
                if eligibility=='full_pool': methods+=['zero_raw','v6_transfer']
                for method in methods:
                    key=(ci,seed,queue,eligibility,method)
                    if key in done: continue
                    configure('nominal',case,queue,eligibility); sa.set_norm_training(False)
                    if method=='v6_transfer':
                        result=tm.collect_episode(agents['task'],agents['machine'],agents['agv'],seed=seed,training=False,collect=False)
                        cost=result[0]; e=AuditEnv.last
                    else:
                        e=AuditEnv(seed=seed)
                        if method=='zero_raw': choose=constant_policy(0.)
                        else:
                            ri=int(method[1:])-1; rule=generate_composite_pdrs()[ri]
                            rule.ready_only=eligibility=='ready_priority'
                            choose=audited_pure_policy(rule,ri)
                        cost=e.run_episode(choose)
                    assert e.done and all(j.completed for j in e.jobs) and np.isfinite(cost)
                    independent=sum(j.weight*max(0,j.completion_time-j.due_date) for j in e.jobs)
                    assert abs(cost-independent)<1e-6
                    assert all(not a.current_task and not a.task_list for a in e.agvs)
                    assert all(not m.current_job and not m.input_buffer for m in e.machines)
                    if fingerprint is not None: assert fingerprint==e.fingerprint
                    fingerprint=e.fingerprint
                    rows.append(dict(case_index=ci,case=case,seed=seed,queue_mode=queue,eligibility=eligibility,
                        method=method,ttc=cost,independent_ttc=independent,done=True,fingerprint=e.fingerprint,
                        makespan=e.current_time,audit=e.audit))
                    done.add(key)
                    atomic(out/'progress.json',dict(status='comparing',completed=len(rows),total=expected))
                atomic(existing,dict(rows=rows,all_completed=len(rows)==expected,seconds=time.time()-started))
        print(f'case={ci} seed={seed} {len(rows)}/{expected}',flush=True)
    assert len(rows)==expected
    atomic(out/'progress.json',dict(status='complete',completed=len(rows),total=expected))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--stage',required=True)
    p.add_argument('--shard',type=int,default=0); p.add_argument('--shards',type=int,default=3)
    a=p.parse_args(); main(a.stage,a.shard,a.shards)
