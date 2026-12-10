import os
os.environ['MAPPO_STRICT'] = '1'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
import torch
import config
import train_mappo as tm
import agent.state_action as sa
from env.shop_env import ShopEnv
from env.job import Job
from env.machine import Machine
from env.agv import AGV

torch.set_num_threads(1)


class CorrectnessTests(unittest.TestCase):
    def setUp(self):
        config.apply_paper_caliber(seat_mode='eatp')
        config.apply_disturbance(jnew=0, breakdown=False, rework=False, transport=False)
        sa._NORMS.clear()
        torch.manual_seed(9)

    def agents(self):
        dims = sa.get_state_dims()
        return {k: tm.PPOAgent(dims[k], sa.CAND_W_DIM[k], name=k) for k in dims}

    def test_future_assignment_preserves_previous_machine_and_location(self):
        e = ShopEnv(seed=123); e.reset(); e.step()
        j = e.task_pool[0]['job']
        m0 = next(m.machine_id for m in e.machines if m.machine_type == j.operations[0]['machine_type'])
        e.step((0, m0, 0)); old_loc = j.location
        ti = next(i for i,t in enumerate(e.task_pool) if t['job'] is j)
        m1 = next(m.machine_id for m in e.machines if m.machine_type == e.task_pool[ti]['machine_type'])
        e.step((ti, m1, 1))
        self.assertEqual(j.operations[0]['machine_id'], m0)
        self.assertEqual(j.operations[1]['machine_id'], m1)
        self.assertEqual(j.location, old_loc)

    def test_final_processing_is_not_order_completion(self):
        j = Job(0,0,10,1,[{'machine_type':0,'processing_time':3,'processing_times':{0:3},'machine_id':0}])
        m = Machine(0,0); m.start_processing(j,0); m.finish_processing(3)
        self.assertFalse(j.completed)
        a = AGV(0); a.reserve_without_wait = False
        a.add_task({'job':j,'type':'to_finished','to':'finished','to_loc':'finished',
                    'pickup_time':1,'delivery_time':2})
        a.start_next_task(3,3); a.finish_task(6)
        self.assertTrue(j.completed); self.assertEqual(j.completion_time,6)

    def test_gae_never_crosses_episode_boundary(self):
        a,r = tm.compute_gae([1,2,1000,2000],[0]*4,[False,True,False,True],1,1)
        np.testing.assert_allclose(a,[3,2,3000,2000])
        np.testing.assert_allclose(r,a)

    def test_popart_preserves_unnormalized_value(self):
        layer = torch.nn.Linear(2,1); x = torch.tensor([[2.,3.]])
        old = layer(x).detach()*4+5
        tm.PopArtNormalizer.rescale_output(layer,5,4,-20,8)
        torch.testing.assert_close(layer(x)*8-20,old)

    def test_schedule_and_noise_period(self):
        ags = self.agents(); a = ags['task']
        tm.prepare_training_episode(ags,0,201); n = a.noise.copy()
        self.assertAlmostEqual(a.opt_actor.param_groups[0]['lr'],5e-5)
        self.assertGreater(np.linalg.norm(n),0)
        tm.prepare_training_episode(ags,99,201); np.testing.assert_array_equal(n,a.noise)
        tm.prepare_training_episode(ags,100,201)
        self.assertAlmostEqual(a.opt_actor.param_groups[0]['lr'],2.5e-5)
        self.assertFalse(np.array_equal(n,a.noise))
        tm.prepare_training_episode(ags,200,201)
        self.assertAlmostEqual(a.opt_actor.param_groups[0]['lr'],1e-5)

    def test_rollout_terminal_reward_and_joint_critic(self):
        ags = self.agents(); tm.prepare_training_episode(ags,0,2)
        r = tm.collect_episode(ags['task'],ags['machine'],ags['agv'],seed=1)
        self.assertTrue(r[-1]['done'])
        self.assertAlmostEqual(r[-1]['reward_total'],r[-1]['reward_expected'],places=6)
        self.assertEqual([len(b) for b in r[2:5]],[r[1]]*3)
        for role,b in zip(ags,r[2:5]):
            self.assertEqual(sum(b.dones),1); self.assertTrue(b.dones[-1])
            self.assertEqual(len(b.critic_states[0]),37)
            self.assertEqual(ags[role].critic.net[0].in_features,37)
            losses = ags[role].update(b)
            self.assertTrue(all(np.isfinite(v) for v in losses.values()))
        self.assertIn(0.,r[3].policy_masks)

    def test_no_ready_task_gate_and_delivery_only_mean(self):
        self.assertFalse(config.REQUIRE_READY_TASK)
        self.assertAlmostEqual(config.TLT_SEC,110.5)
        e = ShopEnv(seed=123); e.reset()
        for task in e.task_pool: task['op_idx'] = 1
        self.assertFalse(e._has_ready_task()); self.assertTrue(e._is_decision_point())

    def test_partial_processing_and_final_delivery_remaining(self):
        e = ShopEnv(seed=1); e.reset(); j=e.jobs[0]; op=j.operations[0]
        mid=next(iter(op['processing_times'])); op['machine_id']=mid
        m=e.machines[mid]; m.start_processing(j,0); pt=m.busy_until
        e.current_time=pt/2
        self.assertAlmostEqual(e.remaining_processing(j,1),pt/2)
        j.current_op_idx=len(j.operations); j.deliveries_completed=len(j.operations)
        e._attribute_cache.clear()
        self.assertAlmostEqual(e.remaining_delivery(j),110.5/60)

    def test_incomplete_schedule_cannot_score_as_zero_tardiness(self):
        e=ShopEnv(seed=1);e.reset()
        self.assertEqual(e.finalize(),float('inf'))

    def test_agv_observation_uses_selected_machine_completion_time(self):
        e=ShopEnv(seed=1);e.reset();task=e.task_pool[0]
        mid=next(m.machine_id for m in e.machines if m.machine_type==task['machine_type'])
        e.machines[mid].busy_until=17
        sa.set_norm_training(False)
        self.assertEqual(sa.build_agv_state(e,task,machine_id=mid)[-1],17)

    def test_sdpt_reads_target_operation_and_includes_delivery(self):
        e=ShopEnv(seed=1);e.reset();task=e.task_pool[0].copy();j=task['job']
        task['op_idx']=1;task['machine_type']=j.operations[1]['machine_type']
        ids,_=sa.score_pdr_machines(e,task)
        for i,mid in enumerate(ids): j.operations[1]['processing_times'][mid]=10+i*10
        e.leg_transport=lambda src,dst: 30 if dst==f'machine_{ids[0]}' else 0
        _,scores=sa.score_pdr_machines(e,task)
        self.assertLess(scores[0,1],scores[1,1])

    def test_exogenous_arrivals_are_fixed_before_policy_draws(self):
        config.apply_disturbance(jnew=5,breakdown=False,rework=False,transport=False)
        a=ShopEnv(seed=9);a.reset()
        for _ in range(100): a.rng.random()
        b=ShopEnv(seed=9);b.reset()
        self.assertEqual([(j.arrival_time,j.due_date,j.operations) for j in a.future_jobs],
                         [(j.arrival_time,j.due_date,j.operations) for j in b.future_jobs])

    def test_machine_fcfs_reservation_waits_for_arrival(self):
        e=ShopEnv(seed=1);e.reset();j=e.jobs[0];mid=next(iter(j.operations[0]['processing_times']))
        m=e.machines[mid];m.reserve_operation(j,0)
        self.assertIsNone(m.pick_next_job())
        j.location=f'machine_{mid}';j.deliveries_completed=1
        m.add_to_input_buffer(j)
        self.assertEqual(len(m.input_buffer),1)
        self.assertIs(m.pick_next_job(),j)

    def test_utilization_counts_elapsed_work_only(self):
        e=ShopEnv(seed=1);e.reset();j=e.jobs[0];mid=next(iter(j.operations[0]['processing_times']))
        m=e.machines[mid];m.start_processing(j,0)
        self.assertAlmostEqual(m.utilization(1),1)
        a=AGV(0);a.reserve_without_wait=False
        a.add_task(dict(job=j,type='to_machine',to=mid,to_loc=f'machine_{mid}',pickup_time=1,delivery_time=2))
        a.start_next_task(0,10)
        self.assertLessEqual(a.utilization(0.5),1)
        self.assertAlmostEqual(a.utilization(5),0.2,places=5)

    def test_agv_waits_for_actual_processing_completion(self):
        e=ShopEnv(seed=1);e.reset();j=e.jobs[0]
        mid=next(iter(j.operations[0]['processing_times']))
        m=e.machines[mid];m.start_processing(j,0);finish=m.busy_until
        a=e.agvs[0];a.reserve_without_wait=False
        task=dict(job=j,type='to_machine',op_idx=1,to=2,
                  to_loc='machine_2',pickup_time=0,delivery_time=2)
        task['from']=f'machine_{mid}'
        a.add_task(task);a.start_next_task(0,ready_time=9999)
        e._begin_ready_deliveries()
        self.assertEqual(a.phase,'waiting')
        self.assertEqual(a.busy_until,float('inf'))
        e.current_time=finish;m.finish_processing(finish)
        e._begin_ready_deliveries()
        self.assertEqual(a.phase,'delivery')
        self.assertEqual(task['delivery_start'],finish)
        self.assertAlmostEqual(a.busy_until,finish+task['delivery_duration'])


if __name__=='__main__':
    unittest.main(verbosity=2)
