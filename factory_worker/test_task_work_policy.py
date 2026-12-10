from copy import deepcopy
from dataclasses import asdict, replace
import json
import unittest

from .runner import torch_runtime
from .test_order_environment import source, order
from .order_environment import OrderDeliveryEnv, WAIT
from .work_features import work_snapshot, absolute_work_minutes


class TaskWorkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.torch = torch_runtime()

    def setup_model(self, nonzero=False):
        from .policy import WorkerCooperativePolicy
        from .task_work_policy import migrate_legacy
        self.torch.manual_seed(940)
        old = WorkerCooperativePolicy(20, 12, 22)
        new = migrate_legacy(old)
        if nonzero:
            with self.torch.no_grad(): new.task_actor.work_weight.fill_(.1)
        return old, new

    def env(self):
        return OrderDeliveryEnv(source(), [order('N'), order('U', 5)], terminal='T')

    def caches(self, model):
        from .task_work_cache import sample_task_work
        env = self.env(); rows = []
        while not env.done:
            env.advance()
            if env.done: break
            d = sample_task_work(model, env); rows.append(d)
            env.start(d.task_id, d.worker_ids)
        return rows, env

    def test_migration_preserves_rng_and_old_roles(self):
        from .task_work_policy import migrate_legacy
        from .paired_common import fingerprint
        old, new = self.setup_model()
        rng = self.torch.get_rng_state().clone(); other = migrate_legacy(old)
        self.assertTrue(self.torch.equal(rng, self.torch.get_rng_state()))
        self.assertEqual(fingerprint(old.task_actor.state_dict()), fingerprint(new.task_actor.base.state_dict()))
        self.assertEqual(fingerprint(old.worker_actor.state_dict()), fingerprint(new.worker_actor.state_dict()))
        self.assertEqual(fingerprint(old.critic.state_dict()), fingerprint(new.critic.state_dict()))
        self.assertEqual(new.task_actor.work_weight.numel(), 64)
        self.assertEqual(int(new.task_actor.work_weight.count_nonzero()), 0)
        self.assertEqual(other.worker_actor[0].in_features, 54)

    def test_absolute_work_partial_progress_and_fixed_unclipped_scale(self):
        s = source(); s['operations'][0]['quantity'] = 100
        env = OrderDeliveryEnv(s, [order()], terminal='T'); oid = 'N/u1/P'
        raw, extra, scale = work_snapshot(env, [oid, WAIT])
        self.assertEqual(raw, [200., 0.]); self.assertGreater(extra[0][0], 1)
        env.start(oid, ('a',)); env.t = 1.
        self.assertEqual(absolute_work_minutes(env, [oid]), [199.])

    def test_no_future_orders_or_announcements_in_new_feature(self):
        a = OrderDeliveryEnv(source(), [order()], terminal='T')
        o = order(); o.update(urgent=True, expedite_request_minutes=5, rush_due_minutes=400)
        b = OrderDeliveryEnv(source(), [o, order('future', 5)], terminal='T')
        self.assertEqual(work_snapshot(a, a.action_ids()), work_snapshot(b, b.action_ids()))
        with self.assertRaises(ValueError): absolute_work_minutes(a, ['future/u1/P'])

    def test_zero_adapter_preserves_stochastic_actions_role_logs_and_rng(self):
        from .masked_delivery import sample_masked
        from .task_work_cache import sample_task_work
        old, new = self.setup_model(); env = self.env()
        for _ in range(20):
            rng = self.torch.get_rng_state().clone()
            a = sample_masked(old, env, version='guided_gate')
            after = self.torch.get_rng_state().clone()
            self.torch.set_rng_state(rng); b = sample_task_work(new, env)
            self.assertTrue(self.torch.equal(after, self.torch.get_rng_state()))
            for field in ('task_id', 'worker_ids', 'old_log_probability', 'old_task_log_probability',
                          'old_crew_log_probability', 'old_value', 'task_mask'):
                self.assertEqual(getattr(a, field), getattr(b, field))

    def test_nonzero_adapter_changes_task_but_not_conditional_worker(self):
        old, model = self.setup_model(nonzero=True); env = self.env()
        ids = env.action_ids(); g = self.torch.tensor(env.global_features()); t = self.torch.tensor(env.task_features(ids))
        i = 0; cs = env.crew_options_for_action(ids[i]); c = self.torch.tensor(env.crew_features_for_action(ids[i], cs))
        e = self.torch.zeros(len(ids), 1); other = e.clone(); other[0] = 2.
        a, ca = model._distributions(g, t, c, i, task_extra=e)
        b, cb = model._distributions(g, t, c, i, task_extra=other)
        self.assertFalse(self.torch.allclose(a.logits, b.logits, atol=1e-7, rtol=0))
        self.assertTrue(self.torch.equal(ca.logits, cb.logits))
        grad = self.torch.autograd.grad(ca.log_prob(self.torch.tensor(0)), model.task_actor.work_weight, allow_unused=True)[0]
        self.assertIsNone(grad)

    def test_aliases_can_receive_distinct_work_gradient_without_an_update(self):
        from .paired_common import fingerprint
        s = source(); s['operations'][1].update(quantity=4, cycle_minutes=2, daily_cap=2)
        env = OrderDeliveryEnv(s, [order()], terminal='T'); ids = ['N/u1/P', 'N/u1/Q']
        old, model = self.setup_model(); before = fingerprint(model.state_dict())
        tf = env.task_features(ids); self.assertEqual(tf[0], tf[1])
        g = self.torch.tensor(env.global_features()); t = self.torch.tensor(tf)
        raw, extra, _ = work_snapshot(env, ids); self.assertNotEqual(raw[0], raw[1])
        x = self.torch.cat((t, g.expand(2, -1)), dim=1)
        scores = model.task_actor(x, self.torch.tensor(extra)).flatten()
        self.assertEqual(float(scores[0].detach()), float(scores[1].detach()))
        grad = self.torch.autograd.grad(scores[1]-scores[0], model.task_actor.work_weight)[0]
        self.assertTrue(bool(self.torch.isfinite(grad).all())); self.assertGreater(float(grad.norm()), 0)
        self.assertEqual(fingerprint(model.state_dict()), before)

    def test_nonzero_policy_replays_with_variable_padding_and_cached_state(self):
        from .task_work_cache import replay_task_work
        from .paired_common import fingerprint
        old, model = self.setup_model(nonzero=True); rows, env = self.caches(model)
        before = fingerprint(model.state_dict())
        self.assertGreater(len({len(d.task_ids) for d in rows}), 1)
        for size in (1, 3, 128):
            stats = replay_task_work(model, rows, minibatch=size)
            self.assertLessEqual(stats['joint_probability_replay_error'], 3e-6)
        env.events.clear(); env.operations.clear()
        self.assertAlmostEqual(float(model.evaluate(rows[0])[0]), rows[0].old_log_probability, places=6)
        self.assertEqual(fingerprint(model.state_dict()), before)

    def test_coherent_feature_change_is_detected_by_nonzero_probability_replay(self):
        from .task_work_cache import replay_task_work
        old, model = self.setup_model(nonzero=True); rows, _ = self.caches(model)
        d = next(d for d in rows if sum(d.task_mask) > 1)
        raw = list(d.task_work_minutes); raw[d.task_index] += 120
        extra = [[v/d.work_scale_minutes] for v in raw]
        with self.assertRaises(RuntimeError): replay_task_work(model, [replace(d, task_work_minutes=raw, task_extra_features=extra)])

    def test_mask_scaling_and_role_error_cancellation_are_rejected(self):
        from .task_work_cache import replay_task_work
        old, model = self.setup_model(); rows, _ = self.caches(model); d = rows[0]
        mask = list(d.task_mask); mask[d.task_index] = False
        with self.assertRaises(ValueError): replay_task_work(model, [replace(d, task_mask=tuple(mask))])
        with self.assertRaises(ValueError): replay_task_work(model, [replace(d, work_scale_minutes=d.work_scale_minutes*2)])
        with self.assertRaises(RuntimeError): replay_task_work(model, [replace(d,
            old_task_log_probability=d.old_task_log_probability+.1, old_crew_log_probability=d.old_crew_log_probability-.1)])

    def test_legacy_entry_paths_fail_instead_of_dropping_new_input(self):
        from .masked_delivery import sample_masked
        from .delivery_learning import update_joint
        old, model = self.setup_model(); rows, _ = self.caches(model)
        with self.assertRaisesRegex(ValueError, 'requires cached extra'): sample_masked(model, self.env(), version='guided_gate')
        with self.assertRaisesRegex(ValueError, 'requires cached extra'): update_joint(model, None, rows[:1], [0.], epochs=0)
        with self.assertRaises(ValueError): model.evaluate(sample_masked(old, self.env(), version='guided_gate'))

    def test_json_roundtrip_and_checkpoint_roundtrip_preserve_cache_evaluation(self):
        from .task_work_cache import TaskWorkDecision, replay_task_work
        old, model = self.setup_model(nonzero=True); rows, _ = self.caches(model)
        restored = [TaskWorkDecision(**json.loads(json.dumps(asdict(d)))) for d in rows]
        copied = deepcopy(model); copied.load_state_dict(deepcopy(model.state_dict()))
        self.assertLessEqual(replay_task_work(copied, restored)['joint_probability_replay_error'], 3e-6)


if __name__ == '__main__': unittest.main()
