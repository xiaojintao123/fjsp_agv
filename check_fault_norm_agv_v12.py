"""Semantic overlap fixtures and exact plain/instrumented physical replays."""
from types import SimpleNamespace as S
import argparse
import math
import fault_norm_agv_v12 as w


def fixtures():
    job=S(job_id=0,completed=False,arrival_time=0.,due_date=5.,weight=2.,current_op_idx=0,
          deliveries_completed=0,location='waiting_agv',current_operation=lambda:dict(machine_type=0))
    machine=S(current_job=job,machine_type=0,machine_id=0,broken_until=0.,input_buffer=[],
              queue_operations={},is_broken=lambda t:False)
    agv=S(current_task=dict(job=job),phase='waiting')
    env=S(jobs=[job],machines=[machine],agvs=[agv])
    ledger=w.TimeLedger();ledger.integrate(env,0.,10.)
    assert ledger.job_time[0]['processing']==10 and sum(ledger.job_time[0].values())==10
    assert ledger.job_late[0]['processing']==10
    assert ledger.resource['agv_material_wait']==10 and ledger.resource['machine_processing']==10
    # Repair-blocked job time is separate from repair resource time.
    machine.current_job=None;machine.broken_until=20.;machine.is_broken=lambda t:True
    agv.current_task=None
    ledger=w.TimeLedger();ledger.integrate(env,0.,10.)
    assert ledger.job_time[0]['repair_wait']==10 and ledger.job_late[0]['repair_wait']==10
    assert ledger.resource['machine_repair']==10 and ledger.resource['machine_available_idle']==0
    # Loaded movement and machine queues cannot also accrue logistics wait.
    machine.broken_until=0.;machine.is_broken=lambda t:False
    agv.current_task=dict(job=job);agv.phase='delivery'
    ledger=w.TimeLedger();ledger.integrate(env,0.,10.)
    assert ledger.job_time[0]['loaded_transport']==10 and ledger.job_time[0]['logistics_wait']==0
    agv.current_task=None;job.location='machine_0';job.deliveries_completed=1
    machine.input_buffer=[job]
    ledger=w.TimeLedger();ledger.integrate(env,0.,10.)
    assert ledger.job_time[0]['machine_queue']==10 and ledger.job_late[0]['machine_queue']==10


def run():
    w.verify();fixtures();agents,best,late=w.load();mapping=[]
    w.base.configure('breakdown',dict(jnew=100,Ag=.025))
    env=w.base.ShopEnv(seed=88030);env.reset();job=env.jobs[0]
    job.current_op_idx=len(job.operations);job.deliveries_completed=len(job.operations)
    task=dict(job=job,type='to_finished',machine_type=None,op_idx=len(job.operations),**{'from':'raw_material'})
    w.sa.load_state_norm(best,expected_dims={r:len(sd['mean']) for r,sd in best.items()})
    w.sa.set_norm_training(True)
    before=w.sa._NORMS['machine'].count
    w.tm.build_machine_state(env,task)
    delta=w.sa._NORMS['machine'].count-before
    assert delta==1., 'Recheck the inactive-state population hypothesis before using it'
    w.sa.set_norm_training(False)
    w.atomic(w.STAGE/'source_audit.json',dict(status='verified',inactive_machine_observation_updates_rms=True,
        inactive_observation_count_delta=delta,best_role_counts={r:s['count'] for r,s in best.items()},
        late_role_counts={r:s['count'] for r,s in late.items()},
        interpretation='Verified implementation behavior; active-only statistics remain a local training-flow candidate, not a proven cause of the TTC gap'))
    for name,arm in w.ARMS.items():
        installed=w.install_norms(arm,best,late,True)
        for role in ('task','machine','agv'):
            expected=(late if arm.get(role+'_norm','best')=='late' else best)[role]
            for key,value in expected.items():w.np.testing.assert_array_equal(installed[role][key],value)
        mapping.append(name)
    checks=[]
    for case in (dict(jnew=100,Ag=.025),dict(jnew=100,Ag=.05)):
        plain=w.episode(agents,best,late,'tbest_mbest_learned',case,61000,False)
        traced=w.episode(agents,best,late,'tbest_mbest_learned',case,61000,True)
        for key in ('ttc','decisions','makespan','completion_times'):
            assert plain[key]==traced[key], f'Instrumentation changed {key}'
        checks.append(dict(case=case,ttc=traced['ttc'],exact_completions_equal=True,
            cancelled_agv_wait=traced['accounting']['resource_minutes']['agv_material_wait_cancelled'],
            job_and_resource_partitions_verified=True))
        w.atomic(w.STAGE/'preflight_progress.json',dict(status='running',completed=len(checks)*2,total=4))
    w.verify()
    w.atomic(w.STAGE/'preflight_gate.json',dict(status='passed',semantic_overlap_fixtures=4,
        physical_replay_schedules=4,plain_vs_observed_exact=True,arm_role_mapping=mapping,
        all_checks=checks,training_episodes_added=0,formal_retraining_allowed=False,
        plan_sha256=w.sha(w.STAGE/'plan.json')))
    w.atomic(w.STAGE/'preflight_progress.json',dict(status='complete',completed=4,total=4))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.parse_args();run()
