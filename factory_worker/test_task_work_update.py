from copy import deepcopy
from dataclasses import replace
import io
import math
import unittest
from .runner import torch_runtime
from .test_order_environment import source, order
from .order_environment import OrderDeliveryEnv
from .delivery_learning import delivery_return
from .delivery_objective import score_deliveries


class TaskWorkUpdateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.torch = torch_runtime()

    def models(self):
        from .policy import WorkerCooperativePolicy
        from .task_work_policy import migrate_legacy
        from .task_work_optimizer import migrate_adam
        t = self.torch; t.manual_seed(941)
        old = WorkerCooperativePolicy(20, 12, 22)
        opt = t.optim.Adam(old.parameters(), lr=3e-4)
        # Nonzero, nonuniform Adam memories make an accidental reset or a
        # same-shape state swap observable without using any factory run.
        for _ in range(2):
            opt.zero_grad()
            sum((i+1)*p.square().sum() for i, p in enumerate(old.parameters())).backward()
            opt.step()
        new = migrate_legacy(old); migrated = migrate_adam(old, opt, new)
        return old, opt, new, migrated

    def caches(self, model):
        from .task_work_cache import sample_task_work
        o = order(); o.update(urgent=True, expedite_request_minutes=0.)
        env = OrderDeliveryEnv(source(), [o, order('U', 5)], terminal='T')
        caches = []; rewards = []; previous = 0.
        while not env.done:
            env.advance()
            if env.done: break
            d = sample_task_work(model, env); caches.append(d)
            env.start(d.task_id, d.worker_ids); env.advance()
            score = score_deliveries(env._original_orders, env.receipts, env.t)
            value = delivery_return(score, env.horizon); rewards.append(value-previous); previous = value
        return caches, rewards

    def test_named_migration_preserves_every_memory_and_new_column_is_cold(self):
        from .task_work_optimizer import optimizer_by_name, mapped_name
        from .paired_common import fingerprint
        old, opt, new, migrated = self.models()
        a, b = optimizer_by_name(old, opt), optimizer_by_name(new, migrated)
        for name, state in a['state'].items():
            self.assertEqual(fingerprint(state), fingerprint(b['state'][mapped_name(name)]))
        self.assertEqual(b['state']['task_actor.work_weight'], {})
        for key in ('lr', 'betas', 'eps', 'weight_decay', 'amsgrad', 'foreach'):
            self.assertEqual(opt.param_groups[0][key], migrated.param_groups[0][key])
            self.assertEqual(opt.param_groups[0][key], migrated.param_groups[1][key])
        self.assertEqual(len(migrated.param_groups), 2)
        self.assertEqual(migrated.param_groups[1]['param_names'], ['task_actor.work_weight'])

    def test_unnamed_legacy_requires_a_certified_layout_and_checks_moments(self):
        from .task_work_optimizer import restore_legacy_adam, LEGACY_ORDER, optimizer_by_name
        from .paired_common import fingerprint
        old, opt, _, _ = self.models(); c = {'optimizer': deepcopy(opt.state_dict())}
        before = fingerprint(c)
        with self.assertRaises(ValueError): restore_legacy_adam(old, c)
        restored = restore_legacy_adam(old, c, certified_order=LEGACY_ORDER)
        self.assertEqual(fingerprint(opt.state_dict()), fingerprint(restored.state_dict()))
        self.assertEqual(before, fingerprint(c))
        broken = deepcopy(c); broken['optimizer']['state'][0]['exp_avg'] = self.torch.zeros(1)
        with self.assertRaises(ValueError): restore_legacy_adam(old, broken, certified_order=LEGACY_ORDER)

    def test_blind_positional_load_and_duplicate_names_are_rejected(self):
        from .task_work_optimizer import make_task_work_checkpoint, load_task_work_checkpoint
        old, opt, new, migrated = self.models()
        with self.assertRaises(ValueError): migrated.load_state_dict(opt.state_dict())
        payload = make_task_work_checkpoint(new, migrated)
        payload['optimizer_param_names'][0][1] = payload['optimizer_param_names'][0][0]
        with self.assertRaises(ValueError): load_task_work_checkpoint(payload)

    def test_reordered_serialized_groups_restore_states_by_name(self):
        from .task_work_optimizer import make_task_work_checkpoint, load_task_work_checkpoint, optimizer_by_name
        from .paired_common import fingerprint
        _, _, new, migrated = self.models(); payload = make_task_work_checkpoint(new, migrated)
        for group, names in zip(payload['optimizer']['param_groups'], payload['optimizer_param_names']):
            group['params'].reverse(); group['param_names'].reverse(); names.reverse()
        other, opt = load_task_work_checkpoint(payload)
        self.assertEqual(fingerprint(new.state_dict()), fingerprint(other.state_dict()))
        self.assertEqual(fingerprint(optimizer_by_name(new, migrated)['state']), fingerprint(optimizer_by_name(other, opt)['state']))

    def test_zero_epoch_is_readonly_and_bad_cache_fails_before_update(self):
        from .task_work_update import update_task_work
        from .paired_common import fingerprint
        _, _, new, opt = self.models(); ds, rs = self.caches(new)
        before = (fingerprint(new.state_dict()), fingerprint(opt.state_dict()), self.torch.get_rng_state().clone())
        self.assertEqual(update_task_work(new, None, ds, rs, epochs=0)['optimizer_steps'], 0)
        self.assertEqual(before[:2], (fingerprint(new.state_dict()), fingerprint(opt.state_dict())))
        self.assertTrue(self.torch.equal(before[2], self.torch.get_rng_state()))
        with self.assertRaises(ValueError): update_task_work(new, opt, ds, [float('nan')]*len(rs))
        with self.assertRaises(ValueError): update_task_work(new, opt, [replace(ds[0], work_scale_minutes=-1)], [0.])
        self.assertEqual(before[:2], (fingerprint(new.state_dict()), fingerprint(opt.state_dict())))

    def test_frozen_neutral_column_matches_the_original_full_ppo_update(self):
        from .delivery_learning import update_joint
        from .task_work_update import update_task_work
        from .task_work_optimizer import optimizer_by_name, mapped_name
        from .paired_common import fingerprint
        old, oldopt, new, newopt = self.models(); ds, rs = self.caches(new)
        new.task_actor.work_weight.requires_grad_(False)
        rng = self.torch.get_rng_state().clone()
        update_joint(old, oldopt, ds, rs, epochs=2, minibatch=3)
        self.torch.set_rng_state(rng); stats = update_task_work(new, newopt, ds, rs, epochs=2, minibatch=3)
        self.assertEqual(stats['optimizer_steps'], math.ceil(len(ds)/3)*2)
        after = dict(new.named_parameters())
        for name, p in old.named_parameters():
            self.assertTrue(self.torch.equal(p, after[mapped_name(name)]), name)
        a, b = optimizer_by_name(old, oldopt)['state'], optimizer_by_name(new, newopt)['state']
        for name, state in a.items(): self.assertEqual(fingerprint(state), fingerprint(b[mapped_name(name)]))

    def test_active_column_updates_with_its_own_step_count(self):
        from .task_work_update import update_task_work
        _, _, new, opt = self.models(); ds, rs = self.caches(new)
        stats = update_task_work(new, opt, ds, rs, epochs=2, minibatch=3)
        state = opt.state[new.task_actor.work_weight]
        self.assertEqual(float(state['step']), stats['optimizer_steps'])
        self.assertGreater(float(new.task_actor.work_weight.detach().norm()), 0)
        self.assertTrue(bool(self.torch.isfinite(state['exp_avg_sq']).all()))
        for n, p in new.named_parameters():
            if n != 'task_actor.work_weight': self.assertEqual(float(opt.state[p]['step']), 2+stats['optimizer_steps'])

    def test_checkpoint_rng_roundtrip_and_next_fresh_update_match(self):
        from .task_work_update import update_task_work
        from .task_work_optimizer import make_task_work_checkpoint, load_task_work_checkpoint, optimizer_by_name
        from .paired_common import fingerprint
        _, _, new, opt = self.models(); ds, rs = self.caches(new)
        update_task_work(new, opt, ds, rs, epochs=1, minibatch=3)
        payload = make_task_work_checkpoint(new, opt, kind='technical_update_fixture')
        buffer = io.BytesIO(); self.torch.save(payload, buffer); buffer.seek(0)
        stored = self.torch.load(buffer, weights_only=False)
        with self.assertRaises(ValueError): load_task_work_checkpoint(stored)
        rng = self.torch.get_rng_state().clone()
        other, otheropt = load_task_work_checkpoint(stored, allow_technical_fixture=True)
        self.assertTrue(self.torch.equal(rng, self.torch.get_rng_state()))
        a, rewards_a = self.caches(new); self.torch.set_rng_state(rng); b, rewards_b = self.caches(other)
        self.assertEqual([d.task_id for d in a], [d.task_id for d in b]); self.assertEqual(rewards_a, rewards_b)
        update_rng = self.torch.get_rng_state().clone()
        update_task_work(new, opt, a, rewards_a, epochs=1, minibatch=3)
        self.torch.set_rng_state(update_rng); update_task_work(other, otheropt, b, rewards_b, epochs=1, minibatch=3)
        self.assertEqual(fingerprint(new.state_dict()), fingerprint(other.state_dict()))
        self.assertEqual(fingerprint(optimizer_by_name(new, opt)), fingerprint(optimizer_by_name(other, otheropt)))


if __name__ == '__main__': unittest.main()
