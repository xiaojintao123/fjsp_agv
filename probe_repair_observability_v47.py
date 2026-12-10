"""Retrospective input probe only; no rollouts,training or kernel changes."""
import copy
import shutil
import subprocess
from pathlib import Path
import fault_worlds_v47 as c
import fault_world_worker_v47 as worker


def main():
    plan=c.verify();rows=[]
    for seed in c.SEEDS:
        w,agents,*_=worker.helper.context(seed)
        for spec in [j for j in plan['jobs'] if j['seed']==seed]:
            original=worker.old.load(spec['path']);changed=copy.deepcopy(original);now=original['env'].current_time
            changes=[]
            for m in changed['env'].machines:
                if m.is_broken(now):
                    old=m.broken_until;delta=(old-now)+1.
                    m.broken_until+=delta;m.current_repair_time+=delta;m.total_repair_time+=delta
                    changes.append(dict(machine=m.machine_id,old_remaining=old-now,new_remaining=m.broken_until-now))
            before=worker.public_signature(w,agents,original);after=worker.public_signature(w,agents,changed)
            differing=[k for k in before if before[k]!=after[k]]
            rows.append(dict(seed=seed,case_index=spec['case_index'],probed=bool(changes),changes=changes,
                all_current_policy_inputs_equal=not differing,changed_public_fields=differing,
                original_snapshot_sha256=spec['sha256']))
    result=dict(status='retrospective_read_only',source_sha256=c.sha(__file__),rows=rows,
        probed_roots=sum(r['probed'] for r in rows),
        current_repair_clock_not_identified_in_probed_inputs=all(r['all_current_policy_inputs_equal'] for r in rows if r['probed']),
        no_scheduling_continuations=0,no_optimizer_steps=0,
        use='interpretation only; current repair timers remain UNCHANGED in every registered v47 world; no future information supplied to a predictor')
    target=c.STAGE/'supplementary_source';target.mkdir(exist_ok=True);shutil.copy2(__file__,target/Path(__file__).name)
    c.atomic(c.STAGE/'repair_observability_probe.json',result)
    subprocess.run(['git','-C',str(c.STAGE),'add','supplementary_source','repair_observability_probe.json'],check=True)
    subprocess.run(['git','-C',str(c.STAGE),'-c','user.name=Codex','-c','user.email=codex@local','commit','-qm','research(review): probe ongoing repair observability without altering world kernel'],check=True)
    print(c.previous.prior.json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
