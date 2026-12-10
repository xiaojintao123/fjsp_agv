"""Historical pre-update capture and pre-AGV conditional machine continuations."""
import argparse
import copy
import gzip
import inspect
import json
import math
import os
import pickle
import random
from pathlib import Path
from types import MethodType

import stage_credit_v43 as c
import joint_machine_policy_v41 as policy
import train_gaussian_pilot_v41 as original_driver
import train_candidate_v32 as driver
import machine_counterfactual_v30 as physical
from check_candidate_v32 import equal


def put(path, value):
    physical.put_pickle(path, value)


def load(path):
    return pickle.loads(Path(path).read_bytes())


def compressed(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.next')
    with gzip.open(temp, 'wt', encoding='utf8', compresslevel=3) as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
    os.replace(temp, path)


def read_compressed(path):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        return json.load(stream)


def native_prob(w, agent, state, features, mask):
    with w.torch.no_grad():
        raw = agent.actor(w.torch.as_tensor(state, dtype=w.torch.float32)[None])[0]
        f, m = agent._feats_tensor(features, mask)
        return w.torch.distributions.Categorical(logits=policy.base.logits('machine', raw, f, m, agent.logit_scale)).probs[0].cpu().numpy()


def capture(seed):
    plan = c.verify()
    window = next(x for x in plan['windows'] if x['seed'] == seed)
    dest = c.STAGE / 'capture' / f'seed_{seed}'
    dest.mkdir(parents=True, exist_ok=True)
    w, agents, cycle, episode, prepare = policy.setup('baseline', seed)
    torch, np, tm, sa = w.torch, w.np, w.tm, w.sa
    start = torch.load(c.source(seed) / 'runtime_previous.pth', map_location='cpu', weights_only=False)
    buffers = {r: tm.RolloutBuffer() for r in agents}
    original_driver.restore(w, agents, cycle, buffers, start)
    history = {r['episode']: r for r in c.lines(c.source(seed) / 'history.jsonl')}
    update = next(r for r in c.lines(c.source(seed) / 'updates.jsonl') if r['episode'] == window['end'])
    reservoirs = {s: random.Random(430000 + seed * 10 + i) for i, s in enumerate(c.STRATA)}
    samples = {s: [] for s in c.STRATA}
    counts = {s: 0 for s in c.STRATA}
    cls = w.legacy.prior.old.CheckedEnv
    own_step, old_step = cls.__dict__.get('step'), cls.step
    old_reward = tm.compute_reward
    native_act = agents['machine'].act
    cur = {}
    anchors = []
    def machine_act(agent, state, feats, deterministic=False, mask=None, critic_state=None):
        result = native_act(state, feats, deterministic, mask, critic_state)
        assert not deterministic
        frame = inspect.currentframe().f_back
        assert frame.f_code is tm.collect_episode.__code__
        loc = frame.f_locals
        mm = np.asarray(mask)
        stratum = f'{int((mm > 0).sum())}/{int((mm != 0).sum())}'
        if stratum in samples:
            counts[stratum] += 1
            selected = samples[stratum]
            slot = len(selected) if len(selected) < 2 else reservoirs[stratum].randrange(counts[stratum])
            if slot < 2:
                env = loc['env']
                clone = copy.deepcopy(env, {id(env.cfg): None})
                mids = list(loc['mids'])
                snapshot = dict(env=clone, norm=copy.deepcopy(sa.state_norm_state_dict()), global_rng=physical.global_rng(w),
                    episode=cur['episode'], decision_index=len(cur['rewards']), buffer_index=cur['offset'] + len(cur['rewards']),
                    task_index=int(loc['ti']), original_machine=int(mids[result[1]]), original_index=int(result[1]),
                    mids=mids, valid_machines=sorted(mid for mid, valid in zip(mids, mm) if valid > 0),
                    previous_ewt=float(loc['prev_ewt']), previous_idle=float(loc['prev_idle']), initial_ewt=float(loc['initial_ewt']),
                    prefix_rewards=list(cur['rewards']), original_machine_value=result[3], original_logprob=result[2],
                    machine_state=np.asarray(state).copy(), machine_features=np.asarray(feats).copy(), machine_mask=mm.copy(),
                    machine_action=np.asarray(result[0]).copy(), critic_state=np.asarray(critic_state).copy(), gs=copy.deepcopy(loc['gs']),
                    case=copy.deepcopy(cycle.case), stratum=stratum, anchor_path=str(cur['anchor']),
                    network_signature=w.initial_signatures(agents), critic_noise={r: a.noise.copy() for r, a in agents.items()},
                    original_probabilities=native_prob(w, agent, state, feats, mask), snapshot_before_current_AGV=True)
                if slot == len(selected): selected.append(snapshot)
                else: selected[slot] = snapshot
        del frame
        return result
    def step(env, action=None):
        if action is not None:
            frame = inspect.currentframe().f_back
            assert frame.f_code is tm.collect_episode.__code__
            cur['actions'].append(physical.action_record(env, action))
            cur['values'].append(float(frame.f_locals['mv']))
            del frame
        return old_step(env, action)
    def reward(env, ewt, idle):
        result = old_reward(env, ewt, idle)
        cur['rewards'].append(float(result[0]))
        return result
    agents['machine'].act = MethodType(machine_act, agents['machine'])
    cls.step, tm.compute_reward = step, reward
    try:
        with physical.fault_observer(cls):
            for ep in range(window['start'], window['end']):
                prepare(); tm.prepare_training_episode(agents, ep, 2000)
                cur = dict(episode=ep + 1, offset=len(buffers['machine']), actions=[], values=[], rewards=[],
                    anchor=dest / f'episode_{ep + 1}' / 'anchor.json')
                problem = dict(index=cycle.index, seed=cycle.problem_seed, case=dict(cycle.case))
                result = episode(agents, cycle.case, cycle.problem_seed, training=True, collect=True)
                env = cls.last
                expected = history[ep + 1]
                assert (result[0], result[1], result[-1]['reward_total'], result[-1]['workload_fingerprint']) == (
                    expected['ttc'], expected['decisions'], expected['reward'], expected['workload_fingerprint'])
                assert problem == expected['problem'] and result[-1]['done']
                assert len(cur['rewards']) == len(cur['actions']) == len(cur['values']) == result[1]
                for role, b in zip(agents, result[2:5]): buffers[role].extend(b)
                if ep + 1 < window['end']: assert len(buffers['task']) < w.config.MEMORY_SIZE
                outcome = physical.ending(w, env, cur['rewards'], cur['values'])
                rng_path = cur['anchor'].with_name('ending_rng.pkl')
                norm_path = cur['anchor'].with_name('ending_norm.pkl')
                put(rng_path, dict(global_rng=physical.global_rng(w), environment_rng=env.rng.getstate()))
                put(norm_path, sa.state_norm_state_dict())
                c.atomic(cur['anchor'], dict(status='complete', episode=ep + 1, problem=problem, actions=cur['actions'],
                    rewards=cur['rewards'], machine_values=cur['values'], full_reward=result[-1]['reward_total'], outcome=outcome,
                    ending_rng_path=str(rng_path), ending_rng_sha256=c.sha(rng_path), ending_norm_path=str(norm_path), ending_norm_sha256=c.sha(norm_path)))
                anchors.append(dict(path=str(cur['anchor']), sha256=c.sha(cur['anchor'])))
                c.atomic(dest / 'progress.json', dict(status='running', phase='recorded_rollout', episode=ep + 1,
                    completed=ep + 1 - window['start'], total=window['end'] - window['start']))
                print('source', seed, 'historical episode', ep + 1, 'exact', flush=True)
    finally:
        agents['machine'].act = native_act
        tm.compute_reward = old_reward
        if own_step is None: delattr(cls, 'step')
        else: cls.step = own_step
    assert len(buffers['task']) >= w.config.MEMORY_SIZE
    assert all(len(samples[s]) == 2 for s in c.STRATA), counts
    pre = copy.deepcopy(driver.capture(w, agents))
    torch.save(pre, dest / 'frozen_policy.pth')
    raw_advantages = {role: tm.compute_gae(b.rewards, b.values, b.dones, .99, .95)[0] for role, b in buffers.items()}
    torch.save(dict(model=pre, buffers={r: vars(b) for r, b in buffers.items()}, raw_advantages=raw_advantages,
        rng=driver.rng(w), episode=window['end']), dest / 'MUC_input.pth')
    density = original_driver.validate_buffer(w, agents['machine'], buffers['machine'], 'baseline')
    equal(density, update['machine_density_check'], torch, np)
    actual_adv = {}
    counts_opt = {r: dict(actor=0, critic=0) for r in agents}
    metrics = {}
    for role, agent in agents.items():
        original_actor_step, original_critic_step = agent.opt_actor.step, agent.opt_critic.step
        def actor_step(*args, **kwargs):
            frame = inspect.currentframe().f_back
            assert frame.f_locals['self'] is agent
            if role == 'machine' and not actual_adv:
                actual_adv.update(standardized=frame.f_locals['adv_t'].detach().clone(), scale=float(frame.f_locals['scale']))
            del frame
            counts_opt[role]['actor'] += 1
            return original_actor_step(*args, **kwargs)
        def critic_step(*args, **kwargs):
            counts_opt[role]['critic'] += 1
            return original_critic_step(*args, **kwargs)
        agent.opt_actor.step, agent.opt_critic.step = actor_step, critic_step
        try: metrics[role] = agent.update(buffers[role])
        finally: agent.opt_actor.step, agent.opt_critic.step = original_actor_step, original_critic_step
        assert counts_opt[role]['actor'] == counts_opt[role]['critic'] == update['optimizer_steps_per_role'][role]
    equal(metrics, update['metrics'], torch, np)
    expected_adv = tm.standardize_advantages(torch.as_tensor(raw_advantages['machine'] / actual_adv['scale'], dtype=torch.float32),
        torch.as_tensor(buffers['machine'].policy_masks), active_only=w.config.MACHINE_ACTIVE_ADV_NORM)
    torch.testing.assert_close(actual_adv['standardized'], expected_adv, rtol=0, atol=2e-6)
    post = copy.deepcopy(driver.capture(w, agents))
    torch.save(post, dest / 'historical_post_MUC.pth')
    torch.save(actual_adv, dest / 'actual_machine_credit.pth')
    locked = []
    b = buffers['machine']
    for stratum in c.STRATA:
        for snapshot in sorted(samples[stratum], key=lambda v: (v['episode'], v['decision_index'])):
            i = snapshot['buffer_index']
            np.testing.assert_array_equal(snapshot['machine_state'], b.states[i])
            np.testing.assert_array_equal(snapshot['machine_action'], b.actions[i])
            assert snapshot['original_logprob'] == b.log_probs[i] and snapshot['original_machine_value'] == b.values[i]
            assert snapshot['original_index'] == b.act_idx[i] and b.policy_masks[i] == 1.
            anchor = c.read(snapshot['anchor_path'])
            action = anchor['actions'][snapshot['decision_index']]
            assert action['machine_id'] == snapshot['original_machine'] and action['task_index'] == snapshot['task_index']
            snapshot['original_action'] = [snapshot['task_index'], snapshot['original_machine'], action['agv_id']]
            snapshot['current_task'] = action
            snapshot['raw_recorded_GAE'] = float(raw_advantages['machine'][i])
            snapshot['standardized_recorded_GAE'] = float(actual_adv['standardized'][i])
            # Compare native probabilities using identical cached observation coordinates.
            snapshot['probabilities_after_update'] = native_prob(w, agents['machine'], snapshot['machine_state'], snapshot['machine_features'], snapshot['machine_mask'])
            index = len(locked)
            path = dest / f'state_{index}.pkl'; put(path, snapshot)
            locked.append(dict(seed=seed, state_index=index, stratum=stratum, episode=snapshot['episode'], case=snapshot['case'],
                path=str(path), sha256=c.sha(path), anchor_path=snapshot['anchor_path'], anchor_sha256=c.sha(snapshot['anchor_path']),
                original_machine=snapshot['original_machine'], machine_ids=[snapshot['original_machine']] + [m for m in snapshot['valid_machines'] if m != snapshot['original_machine']],
                frozen_policy_path=str(dest / 'frozen_policy.pth'), frozen_policy_sha256=c.sha(dest / 'frozen_policy.pth')))
    value = dict(status='complete', seed=seed, recorded_rollouts=window['end'] - window['start'], original_history_and_first_MUC_metrics_exact=True,
        actual_standardized_advantages_observed=True, population=counts, states=locked, anchors=anchors,
        copied_optimizer_steps=counts_opt, new_training_episodes=0, formal_optimizer_steps=0, first_MUC_episode=window['end'],
        MUC_input_sha256=c.sha(dest / 'MUC_input.pth'), post_MUC_sha256=c.sha(dest / 'historical_post_MUC.pth'), plan_sha256=c.sha(c.STAGE / 'plan.json'))
    c.atomic(dest / 'complete.json', value)
    c.atomic(dest / 'progress.json', dict(status='complete', completed=len(locked), total=6, phase='capture_and_credit_verified'))
    c.verify()
    print('source', seed, 'capture and copied native MUC verified', counts_opt, flush=True)


def lock():
    c.verify()
    states = [s for seed in c.SEEDS for s in c.read(c.STAGE / 'capture' / f'seed_{seed}' / 'complete.json')['states']]
    assert len(states) == 18
    assert all(sum(s['seed'] == seed and s['stratum'] == st for s in states) == 2 for seed in c.SEEDS for st in c.STRATA)
    for s in states:
        assert c.sha(s['path']) == s['sha256'] and c.sha(s['frozen_policy_path']) == s['frozen_policy_sha256']
    continuations = sum(len(s['machine_ids']) * c.REPLICATES for s in states)
    assert continuations == 336
    value = dict(status='locked', states=states, continuations=continuations, all_states_locked_before_alternatives=True,
        plan_sha256=c.sha(c.STAGE / 'plan.json'))
    path = c.STAGE / 'state_lock.json'
    if path.exists(): assert c.read(path) == value
    else: c.atomic(path, value)


def next_action(w, agents, env):
    tm, np = w.tm, w.np
    gs = tm.get_global_state(env)
    ts = tm.build_task_state(env, gs); cs = ts.copy()
    _, ti, _, _ = agents['task'].act(ts, tm.task_candidate_features(env), False, tm.task_candidate_mask(env), cs)
    task = env.task_pool[ti]; ms = tm.build_machine_state(env, task, gs); mid = None
    if task['type'] == 'to_machine':
        mids, features = tm.machine_candidate_features(env, task)
        mask = np.asarray([1. if env.machine_available(m) else -1. for m in mids], dtype=np.float32)
        _, mi, _, mv = agents['machine'].act(ms, features, False, mask, cs); mid = mids[mi]
        assert mask[mi] > 0
    else: mv = agents['machine'].value_only(cs)
    avs = tm.build_agv_state(env, task, gs, machine_id=mid)
    aids, ac = tm.agv_candidate_features(env, task)
    _, ai, _, _ = agents['agv'].act(avs, ac, False, None, cs)
    return (ti, mid, aids[ai]), float(mv)


def branch_path(spec, machine, replicate):
    return c.STAGE / 'results' / f'seed_{spec["seed"]}' / f'state_{spec["state_index"]}' / f'm{machine}_r{replicate}.json.gz'


def continuation(w, agents, spec, machine, replicate):
    assert c.sha(spec['path']) == spec['sha256']
    s = load(spec['path']); env = s['env']; env.cfg = w.config
    w.configure('breakdown', s['case']); w.sa.load_state_norm(s['norm']); w.sa.set_norm_training(True)
    physical.restore_rng(w, s['global_rng'])
    if replicate: w.torch.manual_seed(43000000 + spec['seed'] * 1000 + spec['state_index'] * 10 + replicate)
    w.legacy.prior.old.CheckedEnv.last = env
    assert w.initial_signatures(agents) == s['network_signature']
    equal({r: a.noise for r, a in agents.items()}, s['critic_noise'], w.torch, w.np)
    assert env.machine_available(machine) and machine in s['valid_machines']
    task = env.task_pool[s['task_index']]
    assert task['job'].job_id == s['current_task']['job_id'] and task['op_idx'] == s['current_task']['op_idx']
    # Unlike v31, current AGV is selected AFTER the intervened machine.
    avs = w.tm.build_agv_state(env, task, s['gs'], machine_id=machine)
    aids, ac = w.tm.agv_candidate_features(env, task)
    _, ai, _, _ = agents['agv'].act(avs, ac, False, None, s['critic_state'])
    action = (s['task_index'], machine, aids[ai]); mv = s['original_machine_value']
    ewt, idle = s['previous_ewt'], s['previous_idle']
    actions, rewards, values = [], [], []
    with physical.fault_observer(type(env)):
        while not env.done:
            assert s['decision_index'] + len(rewards) < w.tm.MAX_DECISIONS
            actions.append(physical.action_record(env, action)); values.append(mv)
            env.step(action); env.step()
            r, ewt, idle = w.tm.compute_reward(env, ewt, idle); rewards.append(float(r))
            if not env.done: action, mv = next_action(w, agents, env)
    outcome = physical.ending(w, env, rewards, values)
    outcome['full_reward'] = float(sum(s['prefix_rewards'] + rewards))
    assert abs(outcome['full_reward'] - (s['initial_ewt'] - outcome['ttc'] - outcome['idle_penalty'])) < 1e-4
    return dict(status='complete', seed=spec['seed'], state_index=spec['state_index'], machine_id=machine, replicate=replicate,
        actions=actions, rewards=rewards, machine_values=values, outcome=outcome, current_AGV_recomputed_after_machine=True,
        state_sha256=spec['sha256'], plan_sha256=c.sha(c.STAGE / 'plan.json')), dict(
            global_rng=physical.global_rng(w), environment_rng=env.rng.getstate()), w.sa.state_norm_state_dict()


def branches(seed, phase):
    c.verify()
    locked = c.read(c.STAGE / 'state_lock.json')
    if phase == 'branches': assert c.read(c.STAGE / 'original_gate.json')['status'] == 'passed'
    specs = [s for s in locked['states'] if s['seed'] == seed]
    w, agents, _, _, prepare = policy.setup('baseline', seed)
    frozen = w.torch.load(specs[0]['frozen_policy_path'], map_location='cpu', weights_only=False)
    driver.restore(w, agents, frozen); prepare()
    before = copy.deepcopy(driver.capture(w, agents)['agents'])
    total = len(specs) if phase == 'control' else sum(len(s['machine_ids']) * c.REPLICATES for s in specs)
    n = 0
    for spec in specs:
        assert c.sha(spec['frozen_policy_path']) == spec['frozen_policy_sha256']
        anchor = c.read(spec['anchor_path']); assert c.sha(spec['anchor_path']) == spec['anchor_sha256']
        snapshot = load(spec['path'])
        for machine in spec['machine_ids'][:1] if phase == 'control' else spec['machine_ids']:
            for replicate in [0] if phase == 'control' else range(c.REPLICATES):
                path = branch_path(spec, machine, replicate)
                if path.exists(): row = read_compressed(path)
                else:
                    row, end_rng, end_norm = continuation(w, agents, spec, machine, replicate)
                    if machine == spec['original_machine'] and replicate == 0:
                        physical.original_gate(anchor, snapshot, row, end_rng)
                        assert c.sha(anchor['ending_norm_path']) == anchor['ending_norm_sha256']
                        equal(end_norm, load(anchor['ending_norm_path']), w.torch, w.np)
                        assert abs(row['outcome']['suffix_machine_gae'] - snapshot['raw_recorded_GAE']) < 1e-7
                        row['exact_recorded_suffix_and_terminal_RMS_RNG'] = True
                    row['fault_stream_gate'] = physical.fault_gate(anchor, row)
                    assert row['actions'][0]['machine_id'] == machine
                    for key in ('task_index', 'job_id', 'op_idx', 'task_type', 'time'):
                        assert row['actions'][0][key] == snapshot['current_task'][key]
                    equal(before, driver.capture(w, agents)['agents'], w.torch, w.np)
                    compressed(path, row)
                assert row['state_sha256'] == spec['sha256'] and row['plan_sha256'] == c.sha(c.STAGE / 'plan.json')
                n += 1
                c.atomic(c.STAGE / phase / f'seed_{seed}' / 'progress.json', dict(status='running', completed=n, total=total,
                    state_index=spec['state_index'], machine=machine, replicate=replicate))
                print(phase, seed, n, '/', total, flush=True)
    c.verify()
    c.atomic(c.STAGE / phase / f'seed_{seed}' / 'complete.json', dict(status='complete', completed=n, total=total,
        new_training_episodes=0, optimizer_steps=0, network_optimizers_noise_PopArt_frozen=True))
    c.atomic(c.STAGE / phase / f'seed_{seed}' / 'progress.json', dict(status='complete', completed=n, total=total))


def control_gate():
    c.verify()
    states = c.read(c.STAGE / 'state_lock.json')['states']
    for spec in states:
        row = read_compressed(branch_path(spec, spec['original_machine'], 0))
        assert row['exact_recorded_suffix_and_terminal_RMS_RNG']
    c.atomic(c.STAGE / 'original_gate.json', dict(status='passed', exact_original_suffixes=18,
        current_AGV_recomputed=True, original_actions_rewards_values_outcomes_RMS_RNG_exact=True,
        controls_reused_within_336=True, new_training_episodes=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['capture', 'control', 'branches'])
    parser.add_argument('--seed', type=int, choices=c.SEEDS, required=True)
    args = parser.parse_args()
    if args.phase == 'capture': capture(args.seed)
    else: branches(args.seed, args.phase)
