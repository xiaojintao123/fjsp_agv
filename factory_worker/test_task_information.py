import copy
import unittest
from .test_order_environment import source, order
from .order_environment import OrderDeliveryEnv
from .task_information import TaskInformation, available_minutes, probe_selection


class TaskInformationTests(unittest.TestCase):
    def test_absence_union_and_boundary_integration(self):
        w = {'unavailable': [[2, 5], [4, 8], [10, 11]]}
        self.assertEqual(available_minutes(w, 0, 10), 4)
        self.assertEqual(available_minutes(w, 2, 8), 0)
        self.assertEqual(available_minutes(w, 8, 10), 2)
        self.assertEqual(available_minutes(w, 0, 10, True), 10)

    def test_released_information_has_no_future_order_or_announcement_leak(self):
        a = OrderDeliveryEnv(source(), [order()], terminal='T')
        exp = order(); exp.update(urgent=True, expedite_request_minutes=5, rush_due_minutes=400)
        b = OrderDeliveryEnv(source(), [exp, order('future', 5)], terminal='T')
        ids = a.ready()
        self.assertEqual(ids, b.ready())
        self.assertEqual(TaskInformation(a).rows(a, ids), TaskInformation(b).rows(b, ids))

    def test_work_and_busy_capacity_not_double_counted_or_mutated(self):
        s = source(); s['workers'][1]['unavailable'] = [[4, 8]]
        env = OrderDeliveryEnv(s, [order()], terminal='T')
        info = TaskInformation(env)
        oid = 'N/u1/P'
        before = copy.deepcopy((env.t, env.events, env.records, env.completed, env.committed))
        r = info.rows(env, [oid])[oid]
        self.assertEqual(r['remaining_work_minutes'], 4)
        self.assertEqual(r['downstream_work_minutes'], 1)
        self.assertEqual(r['absence_slack_loss_minutes'], 2)
        self.assertEqual(before, (env.t, env.events, env.records, env.completed, env.committed))
        env.start(oid, ('a',)); env.t = 1
        r = info.rows(env, [oid])[oid]
        self.assertEqual(r['remaining_work_minutes'], 3)
        self.assertEqual(r['unstarted_cone_team_person_minutes'], {'t': 3})

    def test_shared_descendant_counted_once(self):
        s = source()
        s['edges'] = [{'parent': 'P', 'child': 'Q', 'ratio': 1, 'type': 'progress'},
                      {'parent': 'P', 'child': 'T', 'ratio': 1, 'type': 'progress'},
                      {'parent': 'Q', 'child': 'T', 'ratio': 1, 'type': 'progress'}]
        env = OrderDeliveryEnv(s, [order()], terminal='T')
        self.assertEqual(TaskInformation(env).rows(env, ['N/u1/P'])['N/u1/P']['downstream_work_minutes'], 2)

    def test_prior_stays_within_mask_and_preserves_frozen_ties(self):
        ids = ['a', 'b', 'c']; mask = [True, True, False]; logits = [1., 2., 100.]
        rows = {k: {'remaining_work_minutes': n} for k, n in zip(ids, [4, 4, 99])}
        self.assertEqual(probe_selection(ids, mask, logits, rows, 'remaining'), 1)
        self.assertEqual(probe_selection(ids, mask, logits, rows, 'frozen'), 1)

    def test_original_action_continuation_matches_complete_schedule(self):
        from .runner import torch_runtime
        torch = torch_runtime()
        from .policy import WorkerCooperativePolicy
        from .audit_task_information import finish
        model = WorkerCooperativePolicy(20, 12, 22)
        for p in model.parameters():
            p.data.zero_()
        case = {'instance': source(), 'orders': [order()]}
        env = OrderDeliveryEnv(case['instance'], case['orders'], terminal='T')
        with torch.inference_mode():
            original, _, states = finish(env, model, case=case, state_times=[0.])
            state = copy.deepcopy(states[0][1])
            forced = states[0][2]['choices']['frozen']
            replay, _, _ = finish(state, model, force=forced, case=case)
        self.assertEqual(env.records, state.records)
        self.assertEqual(original['delivery'], replay['delivery'])
        self.assertEqual(original['schedule_sha256'], replay['schedule_sha256'])
        self.assertEqual(original['return'], replay['return'])


if __name__ == '__main__':
    unittest.main()
