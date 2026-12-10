import unittest
from copy import deepcopy
from .test_order_environment import source,order,drive
from .order_environment import OrderDeliveryEnv
from .absence_audit import ObservedOrderEnv,feasible_crew_witness,interval_summary


class AbsenceAuditTests(unittest.TestCase):
    def test_head_crossover_isolates_task_worker_and_keeps_critic(self):
        from .audit_head_drift import compose_states
        zero={'task_actor.x':1,'worker_actor.x':2,'critic.x':3}
        last={'task_actor.x':4,'worker_actor.x':5,'critic.x':6}
        self.assertEqual(compose_states(zero,last,30,0),{'task_actor.x':4,'worker_actor.x':2,'critic.x':3})
        self.assertEqual(compose_states(zero,last,0,30),{'task_actor.x':1,'worker_actor.x':5,'critic.x':3})
        self.assertEqual(zero,{'task_actor.x':1,'worker_actor.x':2,'critic.x':3})

    def test_observer_preserves_events_and_full_schedule(self):
        orders=[order('N01'),order('N02'),order('U',5)]
        plain=drive(OrderDeliveryEnv(source(),orders,terminal='T'))
        watched=drive(ObservedOrderEnv(source(),orders,terminal='T'))
        self.assertEqual(plain.records,watched.records)
        self.assertEqual(plain.receipts,watched.receipts)
        self.assertAlmostEqual(interval_summary(watched)['observed_minutes'],watched.t)

    def test_independent_witness_detects_representative_coverage_gap(self):
        s=source();s['workers']=[{'id':'a','team':'t','unavailable':[[1,10]]},{'id':'b','team':'t'}]
        env=ObservedOrderEnv(s,[order('N02')],terminal='T')
        oid='N02/u1/P'
        self.assertEqual(env.crew_options(oid),[])
        before=(env.t,deepcopy(env.records),deepcopy(env.events),deepcopy(env.worker_load))
        witness=feasible_crew_witness(env,oid)
        self.assertEqual(witness,('b',));self.assertTrue(env._crew_feasible(oid,witness))
        self.assertEqual(before,(env.t,env.records,env.events,env.worker_load))

    def test_witness_respects_absence_and_shift_constraints(self):
        s=source();s['workers']=[{'id':'a','team':'t','unavailable':[[0,60]]}]
        env=ObservedOrderEnv(s,[order('N02')],terminal='T')
        self.assertIsNone(feasible_crew_witness(env,'N02/u1/P'))
        s=source();s['workers']=[{'id':'a','team':'t','duration_factor':2},{'id':'b','team':'t','duration_factor':.5}]
        env=ObservedOrderEnv(s,[order('N02')],terminal='T');env.t=59
        self.assertEqual(feasible_crew_witness(env,'N02/u1/P'),('b',))


if __name__=='__main__':unittest.main()
