"""Exact v43 continuation reuse with fresh explicit seeds and frozen score probes."""
import argparse
import copy
import time

import value_precision_v44 as c
import stage_credit_worker_v43 as old

torch, np = old.policy.torch, old.policy.np


def context(spec):
    w, agents, _, _, prepare = old.policy.setup('baseline', spec['seed'])
    state = torch.load(spec['frozen_policy_path'], map_location='cpu', weights_only=False)
    old.driver.restore(w, agents, state); prepare()
    return w, agents


def prepare(seed):
    plan = c.verify()
    specs = [s for s in plan['jobs'] if s['seed'] == seed]
    w, agents = context(specs[0]); agent = agents['machine']
    before = copy.deepcopy(old.driver.capture(w, agents))
    rng = old.driver.rng(w)
    root = c.old.STAGE / 'capture' / f'seed_{seed}'
    muc = torch.load(root / 'MUC_input.pth', map_location='cpu', weights_only=False)
    credit = torch.load(root / 'actual_machine_credit.pth', map_location='cpu', weights_only=False)
    scaled = torch.as_tensor(muc['raw_advantages']['machine'] / credit['scale'], dtype=torch.float32)
    active = torch.as_tensor(muc['buffers']['machine']['policy_masks']) > 0
    assert w.config.MACHINE_ACTIVE_ADV_NORM
    mu = scaled[active].mean(); sd = scaled[active].std(unbiased=False) + 1e-5
    expected = torch.where(active, (scaled - mu) / sd, torch.zeros_like(scaled))
    torch.testing.assert_close(expected, credit['standardized'], rtol=0, atol=2e-6)
    descriptors = []
    for spec in specs:
        snapshot = old.load(spec['path'])
        data = c.STAGE / 'descriptors' / c.key(spec); data.mkdir(parents=True, exist_ok=True)
        states = torch.as_tensor(snapshot['machine_state'], dtype=torch.float32)[None]
        f, m = agent._feats_tensor(snapshot['machine_features'], snapshot['machine_mask'])
        params = tuple(agent.actor.parameters())
        with torch.enable_grad():
            raw = agent.actor(states)[0]
            dist = torch.distributions.Categorical(logits=old.policy.base.logits('machine', raw, f, m, agent.logit_scale))
            indices = [snapshot['mids'].index(mid) for mid in spec['machine_ids']]
            pi = dist.probs[0, indices].detach().double().numpy()
            scores = []
            for j, index in enumerate(indices):
                derivatives = torch.autograd.grad(dist.log_prob(torch.tensor([index])).sum(), params,
                    retain_graph=j < len(indices) - 1, allow_unused=True)
                scores.append(torch.cat([torch.zeros_like(p).reshape(-1) if d is None else d.reshape(-1)
                    for p, d in zip(params, derivatives)]).detach().double().numpy())
        scores = np.stack(scores); pi /= pi.sum()
        cached = np.asarray([snapshot['original_probabilities'][j] for j in indices], dtype=float); cached /= cached.sum()
        np.testing.assert_allclose(pi, cached, rtol=0, atol=1e-7)
        norms2 = (scores * scores).sum(1)
        score_sum = (pi[:, None] * scores).sum(0)
        relative = float(np.linalg.norm(score_sum) / max(1e-20, float(np.sqrt(pi @ norms2))))
        assert np.isfinite(scores).all() and float(pi @ norms2) > 1e-20 and relative < 1e-5
        actual = float((torch.tensor(snapshot['raw_recorded_GAE'] / credit['scale'], dtype=torch.float32) - mu) / sd)
        assert abs(actual - snapshot['standardized_recorded_GAE']) < 2e-6
        post = np.asarray([snapshot['probabilities_after_update'][j] for j in indices], dtype=float); post /= post.sum()
        np.savez_compressed(data / 'scores.npz', scores=scores, pi=pi, post_pi=post, norms2=norms2)
        meta = dict(seed=seed, state_index=spec['state_index'], stratum=spec['stratum'], spec=spec,
            machine_ids=spec['machine_ids'], scale=float(credit['scale']), normalization_mean_scaled=float(mu),
            normalization_std_scaled=float(sd), raw_advantage_scale=float(credit['scale']) * float(sd),
            actual_standardized_advantage=snapshot['standardized_recorded_GAE'], actual_raw_advantage=snapshot['raw_recorded_GAE'],
            score_sum_relative_error=relative, actor_parameters=sum(p.numel() for p in params),
            score_parameter_order=[name for name, _ in agent.actor.named_parameters()],
            scores_sha256=c.sha(data / 'scores.npz'), snapshot_sha256=spec['sha256'], plan_sha256=c.sha(c.STAGE / 'plan.json'))
        c.atomic(data / 'descriptor.json', meta)
        descriptors.append(dict(job=c.key(spec), descriptor_sha256=c.sha(data / 'descriptor.json'), score_sum_relative_error=relative))
    old.equal(before, old.driver.capture(w, agents), torch, np)
    old.equal(rng, old.driver.rng(w), torch, np)
    assert all(p.grad is None for p in agent.actor.parameters())
    # Exact physical bridge, not a fresh evaluation stream.
    spec = next(s for s in specs if s['state_index'] == 0)
    row, _, _ = old.continuation(w, agents, spec, spec['original_machine'], 1)
    reference = old.read_compressed(old.branch_path(spec, spec['original_machine'], 1))
    for name in ('actions', 'rewards', 'machine_values', 'outcome', 'state_sha256', 'plan_sha256'):
        assert row[name] == reference[name], name
    old.equal(before['agents'], old.driver.capture(w, agents)['agents'], torch, np)
    bridge = c.STAGE / 'preflight' / f'bridge_{seed}.json.gz'; old.compressed(bridge, row)
    c.atomic(c.STAGE / 'preflight' / f'seed_{seed}.json', dict(status='passed', seed=seed, states_scored=6,
        cached_probabilities_and_normalization_match=True, weighted_score_sum_zero=True,
        model_optimizer_RNG_unchanged_by_autograd=True, optimizer_steps=0, gradient_calculations=sum(len(s['machine_ids']) for s in specs),
        exact_bridge_replays=1, bridge_sha256=c.sha(bridge), descriptors=descriptors, new_training_episodes=0))
    c.verify()
    print('prepared', seed, 'all6 score probes and physical bridge exact', flush=True)


def worker(seed, state_index):
    plan = c.verify()
    assert c.read(c.STAGE / 'preflight/gate.json')['status'] == 'passed'
    spec = next(s for s in plan['jobs'] if (s['seed'], s['state_index']) == (seed, state_index))
    w, agents = context(spec)
    before = copy.deepcopy(old.driver.capture(w, agents)['agents'])
    snapshot = old.load(spec['path']); anchor = c.read(spec['anchor_path'])
    total = len(spec['machine_ids']) * c.FRESH_STREAMS
    dest = c.STAGE / 'progress' / (c.key(spec) + '.json')
    for index in range(c.FRESH_STREAMS):
        for machine in spec['machine_ids']:
            path = c.path(spec, machine, index)
            if path.exists():
                row = old.read_compressed(path)
                assert row['plan_sha256'] == c.sha(c.STAGE / 'plan.json') and row['policy_stream_seed'] == c.stream_seed(spec, index)
                assert row['state_sha256'] == spec['sha256'] and row['replicate'] == index and row['machine_id'] == machine
                continue
            offset = c.helper_offset(spec, index)
            start = time.perf_counter()
            row, _, _ = old.continuation(w, agents, spec, machine, offset)
            assert torch.initial_seed() == c.stream_seed(spec, index)
            assert row['replicate'] == offset
            row['helper_replicate_offset'] = row.pop('replicate')
            row['v43_helper_plan_sha256'] = row.pop('plan_sha256')
            row.update(replicate=index, policy_stream_seed=c.stream_seed(spec, index), plan_sha256=c.sha(c.STAGE / 'plan.json'),
                wall_seconds=time.perf_counter() - start, fault_stream_gate=old.physical.fault_gate(anchor, row))
            assert row['current_AGV_recomputed_after_machine']
            first = row['actions'][0]
            assert first['machine_id'] == machine
            assert all(first[k] == snapshot['current_task'][k] for k in ('task_index', 'job_id', 'op_idx', 'task_type', 'time'))
            old.equal(before, old.driver.capture(w, agents)['agents'], torch, np)
            old.compressed(path, row)
        c.atomic(dest, dict(status='running', completed=c.completed(spec), total=total, complete_paired_streams=index + 1,
            seed=seed, state_index=state_index, optimizer_steps=0))
        print(c.key(spec), 'paired streams', index + 1, '/32', flush=True)
    assert c.completed(spec) == total
    c.verify()
    c.atomic(dest, dict(status='complete', completed=total, total=total, complete_paired_streams=32,
        seed=seed, state_index=state_index, new_training_episodes=0, optimizer_steps=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=['prepare', 'worker'])
    parser.add_argument('--seed', type=int, required=True); parser.add_argument('--state', type=int)
    args = parser.parse_args()
    if args.command == 'prepare': prepare(args.seed)
    else: worker(args.seed, args.state)
