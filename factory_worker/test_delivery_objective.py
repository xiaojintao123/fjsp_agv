import unittest
from .delivery_objective import score_deliveries,delivery_rank,visible_orders,accrued_delivery_cost_increment,DEADLINE_ABS_TOL_MINUTES


def receipt(oid,at,rid=None,n=1):
    return {'order_id':oid,'receipt_id':rid or oid,'time':at,'quantity':n}


class DeliveryObjectiveTests(unittest.TestCase):
    def test_observed_floating_completion_is_not_a_late_order(self):
        orders=[{'id':'N03','release_minutes':0,'due_minutes':15741.699999999986,'quantity':1}]
        score=score_deliveries(orders,[receipt('N03',15741.700000000003)],16000)
        self.assertEqual(score['deadline_violation_count'],0)
        self.assertEqual(score['weighted_tardiness_minutes'],0.)
        self.assertTrue(score['orders'][0]['on_time'])
        self.assertFalse(score['orders'][0]['overdue'])

    def test_deadline_precision_keeps_real_lateness_and_weights(self):
        orders=[{'id':'o','release_minutes':0,'due_minutes':0,'quantity':1,'tardiness_weight':3}]
        for gap,late in [(0.,False),(DEADLINE_ABS_TOL_MINUTES,False),(2*DEADLINE_ABS_TOL_MINUTES,True),(1.9,True)]:
            with self.subTest(gap=gap):
                score=score_deliveries(orders,[receipt('o',gap)],gap)
                self.assertEqual(score['deadline_violation_count'],int(late))
                self.assertEqual(score['weighted_tardiness_minutes'],3*gap if late else 0.)
                self.assertEqual(score['orders'][0]['on_time'],not late)

    def test_unfinished_and_announced_rush_use_same_deadline_precision(self):
        orders=[{'id':'o','release_minutes':0,'due_minutes':20,'rush_due_minutes':10,'urgent':True,
                 'expedite_request_minutes':5,'quantity':1}]
        tiny=score_deliveries(orders,[],10+DEADLINE_ABS_TOL_MINUTES/2)
        self.assertEqual(tiny['deadline_violation_count'],0)
        self.assertIsNone(tiny['orders'][0]['on_time'])
        self.assertFalse(tiny['all_registered_orders_complete'])
        real=score_deliveries(orders,[],10+2*DEADLINE_ABS_TOL_MINUTES)
        self.assertEqual(real['deadline_violation_count'],1)
        self.assertGreater(real['weighted_tardiness_lower_bound'],0.)
        before=score_deliveries(orders,[],4)
        self.assertEqual(before['orders'][0]['effective_due_minutes'],20)

    def setUp(self):
        self.orders=[{'id':'normal','release_minutes':0,'due_minutes':10,'quantity':1},
                     {'id':'rush','release_minutes':2,'due_minutes':12,'quantity':1,'urgent':True}]

    def test_all_promises_dominate_faster_rush_with_normal_delay(self):
        feasible=score_deliveries(self.orders,[receipt('normal',9),receipt('rush',6)],15)
        delayed=score_deliveries(self.orders,[receipt('normal',11),receipt('rush',3)],15)
        self.assertLess(delivery_rank(feasible),delivery_rank(delayed))
        self.assertTrue(delayed['requires_resource_or_deadline_review'])

    def test_earlier_rush_wins_when_both_meet_promises(self):
        fast=score_deliveries(self.orders,[receipt('normal',9),receipt('rush',5)],15)
        slow=score_deliveries(self.orders,[receipt('normal',9),receipt('rush',7)],15)
        self.assertLess(delivery_rank(fast),delivery_rank(slow))

    def test_incomplete_orders_are_not_successes_or_dropped(self):
        score=score_deliveries(self.orders,[receipt('rush',5)],15)
        self.assertEqual(score['released_orders'],2)
        self.assertIsNone(score['on_time_rate'])
        self.assertIsNone(score['weighted_tardiness_minutes'])
        self.assertEqual(score['weighted_tardiness_lower_bound'],5)
        with self.assertRaises(ValueError):delivery_rank(score)

    def test_future_order_and_future_expedite_are_hidden(self):
        orders=[{'id':'o','release_minutes':0,'due_minutes':20,'quantity':1,'urgent':True,'expedite_request_minutes':8},
                {'id':'new','release_minutes':10,'due_minutes':20,'quantity':1,'urgent':True}]
        visible=visible_orders(orders,5)
        self.assertEqual(len(visible),1);self.assertFalse(visible[0]['urgent'])
        self.assertIsNone(visible[0]['expedite_request_minutes'])

    def test_batch_completion_uses_last_required_unit(self):
        orders=[{'id':'o','release_minutes':0,'due_minutes':12,'quantity':3}]
        score=score_deliveries(orders,[receipt('o',3,'a'),receipt('o',8,'b'),receipt('o',20,'c')],20)
        self.assertEqual(score['orders'][0]['completion_minutes'],20)
        self.assertEqual(score['weighted_tardiness_minutes'],8)

    def test_cost_increments_telescope_without_future_leakage(self):
        events=[receipt('normal',11),receipt('rush',6)]
        scores=[accrued_delivery_cost_increment(self.orders,events,a,b) for a,b in [(0,3),(3,7),(7,15)]]
        self.assertEqual(sum(r['deadline_delay_cost'] for r in scores),1)
        self.assertEqual(sum(r['expedite_wait_cost'] for r in scores),4)
        self.assertEqual(score_deliveries(self.orders,events,3)['orders'][1]['completion_minutes'],None)

    def test_explicit_order_identity_and_release_are_enforced(self):
        with self.assertRaises(ValueError):score_deliveries(self.orders,[receipt('rush',1)],15)
        with self.assertRaises(ValueError):score_deliveries(self.orders,[{'time':4,'receipt_id':'x'}],15)
        with self.assertRaises(ValueError):score_deliveries(self.orders,[receipt('normal',5,'x'),receipt('rush',6,'x')],15)


if __name__=='__main__':unittest.main()
