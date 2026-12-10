import unittest
from .delivery_learning import delivery_return
from .delivery_objective import score_deliveries


class DeliveryLearningTests(unittest.TestCase):
    def test_any_on_time_plan_beats_a_faster_late_plan(self):
        orders=[{'id':'N','quantity':1,'release_minutes':0,'due_minutes':10},
                {'id':'U','quantity':1,'release_minutes':0,'due_minutes':100,'urgent':True}]
        def r(n,u):
            receipts=[{'order_id':'N','receipt_id':'n','time':n,'quantity':1},
                      {'order_id':'U','receipt_id':'u','time':u,'quantity':1}]
            return delivery_return(score_deliveries(orders,receipts,max(n,u)),100)
        self.assertGreater(r(10,100),r(11,1))

    def test_faster_urgent_response_wins_with_all_promises_met(self):
        orders=[{'id':'U','quantity':1,'release_minutes':0,'due_minutes':100,'urgent':True}]
        def r(t):
            return delivery_return(score_deliveries(orders,[{'order_id':'U','receipt_id':'u','time':t,'quantity':1}],t),100)
        self.assertGreater(r(10),r(20))


if __name__=='__main__':unittest.main()
