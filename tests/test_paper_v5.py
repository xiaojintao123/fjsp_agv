import os
os.environ['MAPPO_STRICT']='1'
import unittest
from unittest.mock import patch
import numpy as np
import torch
import config
import train_mappo as tm
import agent.state_action as sa
import env.agv as ag
from env.shop_env import ShopEnv
from paper_v5_protocol import configure,ProblemCycle

class PaperV5Tests(unittest.TestCase):
    def tearDown(self):
        config.EATP_INDEX_MODE='literal_eq6';config.CR_REMAINING_MODE='processing_reference6'
        config.EVALUATION_FUZZY_SEED=None

    def test_equation6_includes_current_one_based_operation(self):
        configure('nominal',dict(jnew=0));e=ShopEnv(seed=9);e.reset();t=e.task_pool[0];j=t['job']
        self.assertAlmostEqual(sa._job_eatp(e,j,t),j.operations[0]['processing_time']+config.TLT_SEC/60)
        e.cfg.EATP_INDEX_MODE='pickup_prefix'
        self.assertEqual(sa._job_eatp(e,j,t),0)

    def test_cr_uses_reference_processing_denominator(self):
        configure('nominal',dict(jnew=0));e=ShopEnv(seed=9);e.reset()
        jobs=[e.task_pool[0]['job'],e.task_pool[1]['job']]
        e.task_pool=e.task_pool[:2];e.current_time=0
        jobs[0].due_date=10;jobs[1].due_date=15
        e.remaining_processing=lambda j: 1 if j is jobs[0] else 2
        e.remaining_delivery=lambda j: 9 if j is jobs[0] else 0
        s=sa.score_pdr_tasks(e)
        self.assertGreater(s[1,2],s[0,2])  # CR: 7.5 precedes 10.
        self.assertGreater(s[0,4],s[1,4])  # S/RT: 0 precedes 6.5.

    def test_task_fuzzy_draws_once_for_both_legs(self):
        ag.set_fuzzy(.1,.1,9,scope='task');a=ag.AGV(0);a.reserve_without_wait=False
        a.add_task(dict(pickup_time=2,delivery_time=3))
        with patch.object(ag,'_fuzzy_factor',return_value=1.08) as f:
            a.start_next_task(0,0)
        self.assertEqual(f.call_count,1)
        self.assertAlmostEqual(a.current_task['pickup_duration']/2,a.current_task['delivery_duration']/3)

    def test_scenarios_do_not_leak_fuzzy_transport(self):
        for family in ('transport','nominal','breakdown','rework'):
            configure(family,dict(jnew=0))
            self.assertEqual(config.MAPPO_FUZZY_AMP,.1 if family=='transport' else 0)
            self.assertFalse(config.TASK_CANDIDATES_READY_ONLY)
            self.assertFalse(config.REQUIRE_READY_TASK)

    def test_problem_changes_only_after_update(self):
        cycle=ProblemCycle('transport',50);before=(cycle.problem_seed,dict(cycle.case))
        for _ in range(4):self.assertEqual((cycle.problem_seed,cycle.case),before)
        cycle.after_update();self.assertNotEqual(cycle.problem_seed,before[0])
        replay=ProblemCycle('transport',50);self.assertEqual(replay.case,before[1])

    def test_value_only_noop_does_not_consume_exploration_rng(self):
        torch.set_num_threads(1);a=tm.PPOAgent(20,3,name='machine')
        rng=torch.get_rng_state().clone();v=a.value_only(np.zeros(27,dtype=np.float32))
        self.assertTrue(np.isfinite(v));torch.testing.assert_close(torch.get_rng_state(),rng)

    def test_forecast_does_not_reveal_future_fuzzy_duration(self):
        configure('transport',dict(jnew=0));e=ShopEnv(seed=9);e.reset();j=e.jobs[0]
        a=e.agvs[0];a.phase='delivery'
        a.current_task=dict(job=j,op_idx=0,delivery_time=2.,delivery_start=0.,
                            pickup_start=0.,pickup_time=0.)
        e.current_time=.5;a.busy_until=2.
        first=e._agv_projected_free_time(a);remaining=e.remaining_delivery(j,1)
        a.busy_until=2.2;e._attribute_cache.clear()
        self.assertEqual(e._agv_projected_free_time(a),first)
        self.assertEqual(e.remaining_delivery(j,1),remaining)
        self.assertEqual(remaining,1.5)

if __name__=='__main__':unittest.main()
