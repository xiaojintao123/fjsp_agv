import os
os.environ['MAPPO_STRICT']='1'
import unittest
import config
from env.shop_env import ShopEnv

class AGVConfigTests(unittest.TestCase):
    def setUp(self):
        config.apply_paper_caliber(seat_mode='eatp')
        config.apply_disturbance(jnew=0,breakdown=False,rework=False,transport=False)
        config.MAPPO_FUZZY_AMP=0

    def tearDown(self):config.AGV_RESERVE_WITHOUT_WAIT=False

    def test_configuration_reaches_all_vehicles_before_and_after_reset(self):
        for value in (False,True):
            config.AGV_RESERVE_WITHOUT_WAIT=value
            e=ShopEnv(seed=9)
            self.assertTrue(all(a.reserve_without_wait is value for a in e.agvs))
            e.reset()
            self.assertTrue(all(a.reserve_without_wait is value for a in e.agvs))

    def test_disabled_reservation_departs_for_unready_assigned_task(self):
        config.AGV_RESERVE_WITHOUT_WAIT=False
        e=ShopEnv(seed=9);e.reset();j=e.jobs[0]
        m0=next(iter(j.operations[0]['processing_times']));e.step((0,m0,0))
        i=next(i for i,t in enumerate(e.task_pool) if t['job'] is j)
        self.assertFalse(e._task_ready(j,e.task_pool[i]))
        m1=next(iter(j.operations[1]['processing_times']));e.step((i,m1,1))
        self.assertIs(e.agvs[1].current_task['job'],j)
        self.assertEqual(e.agvs[1].phase,'pickup')
        self.assertFalse(e.agvs[1].is_idle)
        self.assertEqual(len(e.agvs[1].task_list),0)

if __name__=='__main__':unittest.main()
