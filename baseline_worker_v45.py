"""Frozen scheduling data, pre-action observables and unseen-root score checks."""
import argparse
import copy
import inspect
import math
import random
import time
from types import MethodType

import observable_baseline_v45 as c
import stage_credit_worker_v43 as old

torch, np = old.policy.torch, old.policy.np


def context(seed):
    w, agents, _, episode, prepare = old.policy.setup('baseline', seed)
    base = c.ROOT / 'experiments/machine_stage_credit_20261120/capture' / f'seed_{seed}'
    frozen = torch.load(base / 'frozen_policy.pth', map_location='cpu', weights_only=False)
    old.driver.restore(w, agents, frozen); prepare()
    descriptor = c.read(c.ROOT / 'experiments/conditional_value_precision_20261120/descriptors' /
        f'seed_{seed}_state_0/descriptor.json')
    affine = dict(popart_scale=float(agents['machine'].popart.rms.std),
        mu=descriptor['normalization_mean_scaled'], sd=descriptor['normalization_std_scaled'])
    # The behavior critic uses the frozen pre-update PopArt; v44 affine used the
    # historical post-update PopArt. Convert the reference mean/std into raw units.
    affine['mu_raw'] = descriptor['scale'] * affine['mu']
    affine['sd_raw'] = descriptor['scale'] * affine['sd']
    return w, agents, episode, prepare, frozen, affine


def observable(state, feats, mask, critic_state, value, scale):
    """No env, action, chosen resource, IDs, RNG or future labels accepted."""
    f = np.asarray(feats, dtype=float); m = np.asarray(mask)
    stats = []
    for selected in (m > 0, m != 0):
        fs = f[selected]
        assert len(fs)
        stats.extend([fs.mean(0), fs.std(0), fs.min(0), fs.max(0)])
    x = np.concatenate([np.asarray(state), np.asarray(critic_state), *stats,
        np.asarray([(m > 0).sum(), (m != 0).sum(), value / scale, math.log(scale)])]).astype(np.float32)
    assert np.isfinite(x).all()
    return x


def score_probe(w, agent, snapshot):
    states = torch.as_tensor(snapshot['machine_state'], dtype=torch.float32)[None]
    f, m = agent._feats_tensor(snapshot['machine_features'], snapshot['machine_mask'])
    params = tuple(agent.actor.parameters())
    raw = agent.actor(states)[0]
    dist = torch.distributions.Categorical(logits=old.policy.base.logits('machine', raw, f, m, agent.logit_scale))
    indices = [snapshot['mids'].index(mid) for mid in snapshot['valid_machines']]
    scores = []
    for j, index in enumerate(indices):
        ds = torch.autograd.grad(dist.log_prob(torch.tensor([index])).sum(), params,
            retain_graph=j < len(indices) - 1, allow_unused=True)
        scores.append(torch.cat([torch.zeros_like(p).reshape(-1) if d is None else d.reshape(-1)
            for p, d in zip(params, ds)]).detach().double().numpy())
    scores = np.stack(scores); pi = dist.probs[0, indices].detach().double().numpy(); pi /= pi.sum()
    cached = np.asarray(snapshot['original_probabilities'])[indices]; cached = cached / cached.sum()
    np.testing.assert_allclose(pi, cached, atol=1e-7, rtol=0)
    norms = (scores * scores).sum(1)
    relative = float(np.linalg.norm(pi @ scores) / max(1e-20, math.sqrt(float(pi @ norms))))
    score_probe.numeric = dict(dtype='native_float32', native_identity_relative=relative)
    if relative >= 1e-5:
        # Read-only derivative precision fallback. Never cast the deployed actor,
        # alter its probabilities, project away score errors, or update its model.
        native_scores = scores.copy()
        shadow = copy.copy(agent); shadow.actor = copy.deepcopy(agent.actor).double()
        pp = tuple(shadow.actor.parameters())
        rr = shadow.actor(states.double())[0]
        dd = torch.distributions.Categorical(logits=old.policy.logits(shadow, rr, f.double(), m.double()))
        precise_pi = dd.probs[0, indices].detach().numpy(); precise_pi /= precise_pi.sum()
        precise = []
        for j, index in enumerate(indices):
            ds = torch.autograd.grad(dd.log_prob(torch.tensor([index])).sum(), pp,
                retain_graph=j < len(indices) - 1, allow_unused=True)
            precise.append(torch.cat([torch.zeros_like(p).reshape(-1) if d is None else d.reshape(-1)
                for p, d in zip(pp, ds)]).detach().numpy())
        scores = np.stack(precise); norms = (scores * scores).sum(1)
        probability_error = float(np.max(np.abs(precise_pi - pi)))
        relative = float(np.linalg.norm(pi @ scores) / max(1e-20, math.sqrt(float(pi @ norms))))
        score_probe.numeric.update(dtype='float64_copy_at_unchanged_native_probabilities',
            precise_identity_relative=relative, max_probability_error=probability_error,
            relative_score_difference=float(np.linalg.norm(scores - native_scores) / max(np.linalg.norm(scores), 1e-20)))
        assert probability_error < 1e-6
    assert relative < 1e-5 and all(p.grad is None for p in params)
    return scores, pi, norms, relative


def collect(seed):
    plan = c.verify()
    w, agents, episode, prepare, frozen, affine = context(seed)
    cls = w.legacy.prior.old.CheckedEnv
    for job in [j for j in plan['jobs'] if j['seed'] == seed]:
        path = c.Path(job['path'])
        if path.exists():
            receipt = c.read(path.with_suffix('.json')); assert receipt['plan_sha256'] == c.sha(c.STAGE / 'plan.json')
            assert c.sha(path) == receipt['data_sha256']; continue
        old.driver.restore(w, agents, frozen); prepare()
        torch.manual_seed(job['policy_seed']); np.random.seed(job['policy_seed'] % (2**32)); random.seed(job['policy_seed'])
        before = copy.deepcopy(old.driver.capture(w, agents)['agents'])
        native_act = agents['machine'].act
        own_step, native_step, native_reward = cls.__dict__.get('step'), cls.step, w.tm.compute_reward
        cur = dict(actions=[], rewards=[], values=[], xs=[], snapshots=[], eligible=0)
        reservoir = random.Random(450000 + seed * 100 + job['case_index'])
        snapshot = None
        def machine_act(agent, state, feats, deterministic=False, mask=None, critic_state=None):
            nonlocal snapshot
            frame = inspect.currentframe().f_back
            assert frame.f_code is w.tm.collect_episode.__code__ and not deterministic
            loc = frame.f_locals
            mm = np.asarray(mask)
            # The observable vector is constructed before any native machine sample.
            value = agent.value_only(critic_state)
            x = observable(state, feats, mask, critic_state, value, affine['popart_scale'])
            before_rng = old.physical.global_rng(w)
            # A permutation of candidates cannot encode the sampled/current action.
            np.testing.assert_allclose(x, observable(state, np.asarray(feats)[::-1], mm[::-1],
                critic_state, value, affine['popart_scale']), atol=2e-5, rtol=1e-6)
            old.equal(before_rng, old.physical.global_rng(w), torch, np)
            result = native_act(state, feats, deterministic, mask, critic_state)
            assert abs(result[3] - value) < 1e-5
            cur['xs'].append((len(cur['rewards']), x))
            if job['split'] == 'test' and int((mm > 0).sum()) >= 2:
                cur['eligible'] += 1
                if reservoir.randrange(cur['eligible']) == 0:
                    env = loc['env']; mids = list(loc['mids'])
                    snapshot = dict(env=copy.deepcopy(env, {id(env.cfg): None}),
                        norm=copy.deepcopy(w.sa.state_norm_state_dict()), global_rng=old.physical.global_rng(w),
                        episode=0, decision_index=len(cur['rewards']), buffer_index=len(cur['rewards']),
                        task_index=int(loc['ti']), original_machine=int(mids[result[1]]), original_index=int(result[1]),
                        mids=mids, valid_machines=sorted(mid for mid, valid in zip(mids, mm) if valid > 0),
                        previous_ewt=float(loc['prev_ewt']), previous_idle=float(loc['prev_idle']), initial_ewt=float(loc['initial_ewt']),
                        prefix_rewards=list(cur['rewards']), original_machine_value=float(value), original_logprob=result[2],
                        machine_state=np.asarray(state).copy(), machine_features=np.asarray(feats).copy(), machine_mask=mm.copy(),
                        critic_state=np.asarray(critic_state).copy(), gs=copy.deepcopy(loc['gs']), case=copy.deepcopy(job['case']),
                        network_signature=w.initial_signatures(agents), critic_noise={r: a.noise.copy() for r, a in agents.items()},
                        original_probabilities=old.native_prob(w, agent, state, feats, mask), x=x,
                        snapshot_before_current_AGV=True)
            del frame
            return result
        def step(env, action=None):
            if action is not None:
                frame = inspect.currentframe().f_back
                assert frame.f_code is w.tm.collect_episode.__code__
                cur['actions'].append(old.physical.action_record(env, action)); cur['values'].append(float(frame.f_locals['mv']))
                del frame
            return native_step(env, action)
        def reward(env, ewt, idle):
            result = native_reward(env, ewt, idle); cur['rewards'].append(float(result[0])); return result
        agents['machine'].act = MethodType(machine_act, agents['machine']); cls.step = step; w.tm.compute_reward = reward
        start = time.perf_counter()
        try:
            with old.physical.fault_observer(cls):
                result = episode(agents, job['case'], job['instance_seed'], training=True, collect=True)
        finally:
            agents['machine'].act = native_act; w.tm.compute_reward = native_reward
            if own_step is None: delattr(cls, 'step')
            else: cls.step = own_step
        env = cls.last; b = result[3]
        assert result[-1]['done'] and result[0] == result[-1]['independent_ttc']
        assert len(cur['rewards']) == len(cur['actions']) == len(b) == result[1]
        adv = w.tm.compute_gae(b.rewards, b.values, b.dones, .99, .95)[0]
        indices, xs = [], []
        for index, x in cur['xs']:
            if (np.asarray(b.cand_masks[index]) > 0).sum() < 2: continue
            cached = observable(b.states[index], b.cands[index], b.cand_masks[index],
                np.asarray(b.critic_states[index])[:agents['machine'].critic_state_dim], b.values[index], affine['popart_scale'])
            np.testing.assert_allclose(x, cached, rtol=1e-6, atol=2e-5)
            indices.append(index); xs.append(x)
        raw = np.asarray(adv, dtype=float)[indices]
        data = dict(x=np.stack(xs), y=raw / affine['popart_scale'], raw_gae=raw,
            decision_indices=np.asarray(indices), job=job, affine=affine, plan_sha256=c.sha(c.STAGE / 'plan.json'))
        path.parent.mkdir(parents=True, exist_ok=True); torch.save(data, path)
        old.equal(before, old.driver.capture(w, agents)['agents'], torch, np)
        receipt = dict(status='complete', job=job, rows=len(xs), decisions=result[1], ttc=result[0],
            reward=result[-1]['reward_total'], workload_fingerprint=result[-1]['workload_fingerprint'],
            data_sha256=c.sha(path), plan_sha256=c.sha(c.STAGE / 'plan.json'), affine=affine,
            PPO_optimizer_steps=0, wall_seconds=time.perf_counter() - start)
        if job['split'] == 'test':
            assert snapshot is not None
            di = snapshot['decision_index']; snapshot['current_task'] = cur['actions'][di]
            root = c.STAGE / 'roots' / key_from_job(job); root.mkdir(exist_ok=True)
            old.put(root / 'snapshot.pkl', snapshot)
            outcome = old.physical.ending(w, env, cur['rewards'], cur['values'])
            anchor = dict(actions=cur['actions'], rewards=cur['rewards'], machine_values=cur['values'], outcome=outcome)
            c.atomic(root / 'anchor.json', anchor)
            old.put(root / 'ending_rng.pkl', dict(global_rng=old.physical.global_rng(w), environment_rng=env.rng.getstate()))
            old.put(root / 'ending_norm.pkl', w.sa.state_norm_state_dict())
            scores, pi, norms, error = score_probe(w, agents['machine'], snapshot)
            np.savez_compressed(root / 'scores.npz', scores=scores, pi=pi, norms2=norms)
            c.atomic(root / 'descriptor.json', dict(seed=seed, case_index=job['case_index'], state_index=job['case_index'],
                path=str(root / 'snapshot.pkl'), sha256=c.sha(root / 'snapshot.pkl'),
                anchor_path=str(root / 'anchor.json'), anchor_sha256=c.sha(root / 'anchor.json'),
                original_machine=snapshot['original_machine'], machine_ids=snapshot['valid_machines'],
                affine=affine, score_sum_relative_error=error, scores_sha256=c.sha(root / 'scores.npz'),
                score_numeric=score_probe.numeric,
                reservoir_population=cur['eligible'], decision_index=di, case=job['case'],
                plan_sha256=c.sha(c.STAGE / 'plan.json')))
            old.equal(before, old.driver.capture(w, agents)['agents'], torch, np)
        c.atomic(path.with_suffix('.json'), receipt)
        c.atomic(c.STAGE / 'progress' / f'collect_{seed}.json', receipt)
        print(seed, job['case_index'], job['split'], len(xs), 'rows', round(receipt['wall_seconds'], 1), 's', flush=True)
    c.verify()


def key_from_job(job):
    return c.key(job['seed'], job['case_index'])


def branches(seed):
    c.verify(); lock = c.read(c.STAGE / 'prediction_lock.json')
    w, agents, _, prepare, frozen, _ = context(seed)
    before = copy.deepcopy(old.driver.capture(w, agents)['agents'])
    for ci in range(6):
        name = c.key(seed, ci); root = c.STAGE / 'roots' / name
        spec = c.read(root / 'descriptor.json')
        for file in ('snapshot.pkl', 'scores.npz', 'predictions.json', 'descriptor.json'):
            assert c.sha(root / file) == lock['roots'][name][file]
        s = old.load(spec['path']); anchor = c.read(spec['anchor_path'])
        dest = c.STAGE / 'continuations' / name; dest.mkdir(exist_ok=True)
        if not (dest / 'bridge.json').exists():
            row, rng, norms = old.continuation(w, agents, spec, spec['original_machine'], 0)
            di = s['decision_index']
            for field in ('actions', 'rewards', 'machine_values'):
                assert row[field] == anchor[field][di:], field
            assert row['outcome']['ttc'] == anchor['outcome']['ttc']
            assert abs(row['outcome']['full_reward'] - sum(anchor['rewards'])) < 1e-7
            old.equal(rng, old.load(root / 'ending_rng.pkl'), torch, np)
            old.equal(norms, old.load(root / 'ending_norm.pkl'), torch, np)
            c.atomic(dest / 'bridge.json', dict(status='passed', exact_suffix_and_RNG_norm=True))
        for r in range(8):
            explicit = 45000000 + seed * 100000 + ci * 1000 + r
            offset = explicit - (43000000 + seed * 1000 + ci * 10)
            for mid in spec['machine_ids']:
                path = dest / f'm{mid}_r{r}.json.gz'
                if path.exists():
                    cached = old.read_compressed(path)
                    assert cached['plan_sha256'] == c.sha(c.STAGE / 'plan.json') and cached['policy_seed'] == explicit
                    continue
                start = time.perf_counter()
                row, _, _ = old.continuation(w, agents, spec, mid, offset)
                assert torch.initial_seed() == explicit
                row.update(helper_replicate_offset=row['replicate'], v43_helper_plan_sha256=row['plan_sha256'],
                    replicate=r, policy_seed=explicit, plan_sha256=c.sha(c.STAGE / 'plan.json'),
                    wall_seconds=time.perf_counter() - start)
                old.equal(before, old.driver.capture(w, agents)['agents'], torch, np)
                old.compressed(path, row)
            c.atomic(c.STAGE / 'progress' / f'branches_{seed}.json', dict(seed=seed, case_index=ci, paired_streams=r + 1,
                complete=len(list((c.STAGE / 'continuations').glob('*/m*_r*.json.gz'))), PPO_optimizer_steps=0))
            print(name, r + 1, '/8', flush=True)
    c.verify()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('command', choices=['collect', 'branches']); p.add_argument('--seed', type=int, required=True)
    args = p.parse_args()
    collect(args.seed) if args.command == 'collect' else branches(args.seed)
