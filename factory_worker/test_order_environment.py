import copy
import unittest
from .order_environment import OrderDeliveryEnv,audit_order_schedule
from .order_data import reference_rollout


def source():
    return {'operations':[
      {'id':'P','quantity':2,'daily_cap':2,'cycle_minutes':2,'crews':{'t':1},'equipment':{'m':1}},
      {'id':'Q','quantity':1,'daily_cap':4,'cycle_minutes':1,'crews':{'t':1},'equipment':{'m':1}},
      {'id':'T','quantity':1,'daily_cap':4,'cycle_minutes':1,'crews':{'t':1},'equipment':{'m':1}}],
      'edges':[{'parent':'P','child':'T','ratio':1,'type':'progress'}],
      'workers':[{'id':'a','team':'t'},{'id':'b','team':'t'}],
      'equipment':{'m':2},'external_per_operation':{},'day_minutes':60,'horizon':600}


def order(oid='N',release=0):
    return {'id':oid,'quantity':1,'release_minutes':release,'due_minutes':500,'urgent':False}


def drive(env):
    while not env.done:
        env.advance()
        if env.done:break
        oid=env.ready()[0];env.start(oid,env.crew_options(oid)[0])
    return env


class OrderEnvironmentTests(unittest.TestCase):
    def test_expansion_preserves_order_ids_and_real_acceptance(self):
        env=drive(OrderDeliveryEnv(source(),[order()],terminal='T'))
        self.assertEqual(len(env.records),4)
        self.assertEqual(env.receipts[0]['order_id'],'N')
        self.assertTrue(audit_order_schedule(env)['valid'])
        self.assertGreaterEqual(env.receipts[0]['time'],max(env.finish_times.values()))

    def test_normalized_progress_needs_all_parent_units(self):
        env=OrderDeliveryEnv(source(),[order()],terminal='T')
        env.start('N/u1/P',('a',));env.advance()
        self.assertNotIn('N/u1/T',env.ready())
        self.assertEqual(env.edges['N/u1/T'][0][1],2)

    def test_source_family_daily_cap_shared_across_orders(self):
        env=drive(OrderDeliveryEnv(source(),[order('N1'),order('N2')],terminal='T'))
        self.assertTrue(audit_order_schedule(env)['valid'])
        first_day=[r for r in env.records if r['family']=='P' and r['day']==0]
        self.assertEqual(len(first_day),2)
        self.assertGreaterEqual(env.t,60)

    def test_dynamic_arrival_has_no_future_input_leak(self):
        a=OrderDeliveryEnv(source(),[order()],terminal='T')
        b=OrderDeliveryEnv(source(),[order(),order('U',5)],terminal='T')
        self.assertEqual(a.global_features(),b.global_features())
        self.assertEqual(a.ready(),b.ready())
        self.assertFalse(b.can_wait())
        drive(b)
        self.assertTrue(all(r['start']>=5 for r in b.records if r['order_id']=='U'))
        self.assertEqual({r['order_id'] for r in b.receipts},{'N','U'})
        self.assertTrue(audit_order_schedule(b)['valid'])

    def test_expedite_not_visible_before_announcement(self):
        o=order();o.update({'urgent':True,'expedite_request_minutes':5})
        env=OrderDeliveryEnv(source(),[o],terminal='T')
        self.assertEqual(env._order_features('N')[0],0)
        env.t=5;self.assertEqual(env._order_features('N')[0],1)

    def test_wait_is_not_a_free_infinite_action(self):
        env=OrderDeliveryEnv(source(),[order()],terminal='T')
        with self.assertRaises(ValueError):env.wait()
        env.start('N/u1/P',('a',));before=env.t;env.wait()
        self.assertGreater(env.t,before)

    def test_episode_reset_restores_dynamic_order_state(self):
        env=drive(OrderDeliveryEnv(source(),[order(),order('U',5)],terminal='T'))
        env.reset()
        self.assertEqual(env.t,0);self.assertFalse(env.receipts)
        self.assertEqual(env.released_ids,{'N'})


if __name__=='__main__':unittest.main()
