import os
os.environ['MAPPO_STRICT'] = '1'
import unittest
import numpy as np
import torch
import config
import agent.state_action as sa
import train_mappo as tm
from env.job import Job
from env.machine import Machine
from env.shop_env import ShopEnv
from paper_v7_protocol import configure
from composite_pdr import generate_composite_pdrs


class PaperV7Tests(unittest.TestCase):
    def setUp(self):
        configure('nominal', dict(jnew=0))
        sa._NORMS.clear()

    def tearDown(self):
        config.MACHINE_QUEUE_MODE = 'assignment_fcfs'
        config.DECODE_FILTER_ORDER = 'before_priority'
        config.METHOD_VERSION = 6

    def job(self, jid):
        return Job(jid, 0, 40, 1, [dict(machine_type=0, processing_time=10,
                                      processing_times={0:10}, machine_id=0)])

    def test_fcfs_follows_actual_arrival_not_advance_assignment(self):
        m = Machine(0, 0, queue_mode='arrival_fcfs'); early, late = self.job(0), self.job(1)
        m.reserve_operation(early, 0); m.reserve_operation(late, 0)
        late.location = 'machine_0'; late.deliveries_completed = 1
        m.add_to_input_buffer(late)
        self.assertIs(m.pick_next_job(), late)
        self.assertIn(early, m.input_buffer)
        self.assertIsNone(m.pick_next_job())

    def test_two_arrived_jobs_follow_arrival_order(self):
        m = Machine(0, 0, queue_mode='arrival_fcfs'); a, b = self.job(0), self.job(1)
        for j in (a,b):
            m.reserve_operation(j, 0); j.location = 'machine_0'; j.deliveries_completed = 1
        m.add_to_input_buffer(b); m.add_to_input_buffer(a)
        self.assertIs(m.pick_next_job(), b); self.assertIs(m.pick_next_job(), a)

    def test_task_normalization_includes_unavailable_candidate_but_excludes_padding(self):
        raw = torch.zeros((1,5))
        feats = torch.tensor([[[1.,0,0,0,0,0], [0.,0,0,0,0,.15], [10.,0,0,0,0,0], [100.,0,0,0,0,0]]])
        mask = torch.tensor([[1.,1.,-1.,0.]])
        logits = tm.candidate_logits('task', raw, feats, mask, 1.)[0].numpy()
        expected = sa.candidate_final_scores(np.zeros(5), feats[0,:3].numpy(), 5, role='task')
        np.testing.assert_allclose(logits[:2], expected[:2], atol=1e-6)
        self.assertEqual(int(np.argmax(logits)),1)
        self.assertLess(logits[2],-1e6); self.assertLess(logits[3],-1e6)

    def test_faulty_machine_is_in_statistics_but_cannot_be_selected(self):
        e = ShopEnv(seed=2); e.reset(); task = e.task_pool[0]
        all_ids = [m.machine_id for m in e.machines if m.machine_type == task['machine_type']]
        e.machines[all_ids[0]].broken_until = 99
        ids, feats = sa.machine_candidate_features(e, task)
        self.assertEqual(ids, all_ids)
        for raw in (np.zeros(3), np.array([100.,-100.,50.])):
            self.assertNotEqual(sa.decode_machine_action(raw,e,task),all_ids[0])
        self.assertNotEqual(generate_composite_pdrs()[0].decide_machine(e,task),all_ids[0])
        state = sa.build_machine_state(e,task)
        # global12 + SF5: mean/std util, meanCTM, mean/stdDPT, fault ratio, EATP/EWTP
        self.assertAlmostEqual(float(state[12+5]),1/len(all_ids),places=6)

    def test_v7_keeps_full_pool_and_paper_action_dimensions(self):
        self.assertFalse(config.REQUIRE_READY_TASK)
        self.assertFalse(config.TASK_CANDIDATES_READY_ONLY)
        self.assertEqual(sa.CAND_W_DIM,dict(task=5,machine=3,agv=3))
        self.assertEqual(config.W_ADJ_VALUES,dict(task=5.,machine=1.,agv=5.))


if __name__ == '__main__':
    unittest.main()
