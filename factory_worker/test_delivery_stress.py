import copy
import unittest
from .test_order_environment import source, order, drive
from .order_environment import OrderDeliveryEnv
from .delivery_stress_data import promises_from_receipts, replay_witness


class DeliveryStressTests(unittest.TestCase):
    def witness(self):
        s = source(); s['workers'][0]['unavailable'] = [[0, 3]]
        orders = [order('N'), order('U', 5)]
        env = drive(OrderDeliveryEnv(s, orders, terminal='T'))
        return s, orders, env

    def test_zero_slack_joint_witness_replays_exactly(self):
        s, orders, old = self.witness()
        new = promises_from_receipts(orders, old.receipts, old.t, 0)
        env, audit = replay_witness(s, new, old.records, terminal='T')
        self.assertEqual(env.records, old.records)
        self.assertEqual(env.receipts, old.receipts)
        self.assertEqual(audit['delivery']['weighted_tardiness_minutes'], 0)
        self.assertEqual(orders[0]['due_minutes'], 500)

    def test_absence_pair_preserves_promises_and_allows_witness_idle(self):
        s, orders, old = self.witness()
        new = promises_from_receipts(orders, old.receipts, old.t, 60)
        s0 = copy.deepcopy(s)
        for w in s0['workers']: w['unavailable'] = []
        env, audit = replay_witness(s0, new, old.records, terminal='T')
        self.assertEqual(env.records, old.records)
        self.assertEqual(audit['delivery']['deadline_violation_count'], 0)

    def test_corrupt_duration_and_impossible_due_are_rejected(self):
        s, orders, old = self.witness()
        new = promises_from_receipts(orders, old.receipts, old.t, 0)
        records = copy.deepcopy(old.records); records[0]['end'] += 1
        with self.assertRaises(ValueError): replay_witness(s, new, records, terminal='T')
        new[0]['due_minutes'] = -1
        with self.assertRaises(ValueError): replay_witness(s, new, old.records, terminal='T')

    def test_incomplete_or_negative_slack_not_a_certificate(self):
        s, orders, old = self.witness()
        with self.assertRaises(ValueError): promises_from_receipts(orders, [], old.t, 0)
        with self.assertRaises(ValueError): promises_from_receipts(orders, old.receipts, old.t, -1)


if __name__ == '__main__': unittest.main()
