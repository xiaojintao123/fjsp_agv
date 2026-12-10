"""Physical, density, persistence and fixed-checkpoint fault decomposition checks."""
from pathlib import Path
import argparse
import copy
import json
import tempfile
import fault_factorial_v11 as w

torch, np, tm, sa = w.torch, w.np, w.tm, w.sa


def equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b); return
    if isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b); return
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a: equal(a[key], b[key])
        return
    if isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b): equal(x, y)
        return
    assert a == b


def build(cell, seed=88020):
    w.prepare(cell); w.configure('breakdown', dict(jnew=100)); sa._NORMS.clear()
    dims = sa.get_state_dims(); agents = {}
    for index, role in enumerate(w.ex.ROLES):
        torch.manual_seed(seed + 104729 * (index + 1))
        agents[role] = tm.PPOAgent(dims[role], sa.CAND_W_DIM[role], name=role)
    return agents, dims


def unit():
    w.verify(); reference = None; rng = np.random.default_rng(2026110311)
    tmpbase = w.STAGE / 'unit_temporary'; tmpbase.mkdir(exist_ok=True)
    for cell in w.FACTORS:
        agents, dims = build(cell)
        states = {role: {part: copy.deepcopy(getattr(a, part).state_dict())
                  for part in ('actor', 'critic')} for role, a in agents.items()}
        if reference is None: reference = states
        else: equal(reference, states)
        for role, agent in agents.items():
            obs = torch.from_numpy(rng.normal(size=(12, dims[role])).astype(np.float32))
            mean, std = agent.actor(obs)
            assert bool(torch.all(std == 1)) and bool(torch.isfinite(mean).all())
            if role == 'machine' and cell in ('cap_only', 'both'):
                assert bool((mean.norm(dim=-1) <= 1.000001).all())
        # Exact saved preprocessing, architecture and distribution contracts.
        with tempfile.TemporaryDirectory(dir=tmpbase) as temp:
            w.ex.save(agents, dims, Path(temp), w.prepare(cell, agents))
            loaded = w.load_model(temp, cell)
            for role in agents:
                equal(agents[role].actor.state_dict(), loaded[role].actor.state_dict())
                equal(agents[role].critic.state_dict(), loaded[role].critic.state_dict())
                obs = torch.from_numpy(rng.normal(size=(5, dims[role])).astype(np.float32))
                torch.testing.assert_close(agents[role].actor(obs)[0], loaded[role].actor(obs)[0], rtol=0, atol=0)
    w.old.prepare('reference_relu')
    dims = sa.get_state_dims()
    for index, role in enumerate(w.ex.ROLES):
        torch.manual_seed(88020 + 104729 * (index + 1))
        agent = tm.PPOAgent(dims[role], sa.CAND_W_DIM[role], name=role)
        for part in ('actor', 'critic'):
            equal(reference[role][part], getattr(agent, part).state_dict())
    # Preserve the concrete scale-rounding regression rather than loosen epsilon.
    event = w.read(w.old.STAGE / 'observer_recovery/diagnosis.json')['counterexample']
    w.prepare('control')
    raw = torch.tensor(event['raw']); f = torch.tensor(event['features']); mask = torch.tensor(event['mask'])
    assert int(tm.select_candidate_indices('machine', raw, f, mask, 6).item()) == event['selected']
    assert int(tm.select_candidate_indices('machine', raw, f, mask, 1).item()) != event['selected']
    w.atomic(w.STAGE / 'unit_validation.json', dict(status='passed', paired_initial_parameters_all_roles=True,
        profile_bundle_roundtrips=4, gaussian_sigma=1, concrete_scaled_argmax_regression=True,
        source_v10_unchanged=True, v10_common_initialization_exact=True,
        plan_sha256=w.sha(w.STAGE / 'plan.json')))


def preflight():
    from train_fault_factorial_v11 import train
    continuous = w.STAGE / 'preflight/continuous'
    for cell in ('cap_only', 'tie_only'):
        path = train('breakdown', cell, 88020, episodes=8, validation_every=64, out=continuous)
        first = torch.load(path / 'runtime_previous.pth', map_location='cpu', weights_only=False)
        last = torch.load(path / 'runtime_latest.pth', map_location='cpu', weights_only=False)
        assert first['episode'] == 0 and last['episode'] == 8 and last['updates'] > 0
        for role in w.ex.ROLES:
            for part in ('actor', 'critic'):
                assert any(not torch.equal(v, first['agents'][role][part][k])
                           for k, v in last['agents'][role][part].items())
        agents = w.load_model(path / 'best', cell)
        result = w.checked_episode(agents, 'breakdown', dict(jnew=100), 88021, training=True, collect=True)
        checks = 0
        for role, buffer in zip(w.ex.ROLES, result[2:5]):
            for i in range(0, len(buffer), max(1, len(buffer) // 24)):
                if not buffer.policy_masks[i]: continue
                with torch.no_grad():
                    mean, std = agents[role].actor(torch.as_tensor(buffer.states[i])[None])
                    lp = torch.distributions.Normal(mean, std).log_prob(torch.as_tensor(buffer.actions[i])[None]).sum(-1)
                    np.testing.assert_allclose(lp.item(), buffer.log_probs[i], rtol=0, atol=1e-5)
                    f, mask = agents[role]._feats_tensor(buffer.cands[i], buffer.cand_masks[i])
                    index = tm.select_candidate_indices(role, torch.as_tensor(buffer.actions[i])[None], f, mask,
                                                       agents[role].logit_scale)
                    assert int(index.item()) == buffer.act_idx[i]
                checks += 1
        w.atomic(w.STAGE / f'preflight_{cell}.json', dict(status='passed', episodes=8,
            all_networks_updated=True, sampling_reconstruction_checks=checks))
    resumed_out = w.STAGE / 'preflight/resumed'
    train('breakdown', 'cap_only', 88020, episodes=8, validation_every=64, stop_after=4, out=resumed_out)
    path = train('breakdown', 'cap_only', 88020, episodes=8, validation_every=64, out=resumed_out)
    a = torch.load(continuous / 'cap_only/breakdown/seed_88020/runtime_latest.pth', map_location='cpu', weights_only=False)
    b = torch.load(path / 'runtime_latest.pth', map_location='cpu', weights_only=False)
    for key in ('record', 'dims', 'episode', 'updates', 'best', 'best_ep', 'norm', 'buffers', 'agents',
                'torch_rng', 'numpy_rng', 'python_rng'):
        equal(a[key], b[key])
    assert a['cycle']['rng'].getstate() == b['cycle']['rng'].getstate()
    unit(); w.verify()
    w.atomic(w.STAGE / 'preflight_gate.json', dict(status='passed', training_episodes=24,
        validation_schedules=90, extra_density_check_schedules=2,
        continuous_vs_4plus4_bitwise_equal=True, formal_retraining_allowed=False,
        plan_sha256=w.sha(w.STAGE / 'plan.json')))


def evaluation(cell, seed, stage, ties, phase):
    plan = w.read(w.STAGE / 'plan.json')
    source = w.folder(cell, seed, phase=phase)
    locked = w.sha(source / 'checkpoint_manifest.json')
    dest = w.STAGE / stage / f'{cell}_seed_{seed}_ties_{ties}'
    dest.mkdir(parents=True, exist_ok=True)
    agents = w.load_model(source, cell)
    if ties != 'saved':
        assert stage == 'mechanism'
        w.config.MACHINE_TIE_POLICY = 'learned_pdr' if ties == 'on' else 'first'
    else:
        selection = w.read(w.STAGE / 'selection.json')
        assert selection['screen_passed'] and cell in ('baseline', selection['selected_cell'])
        key = f'{cell}/{seed}'
        locks = w.read(w.STAGE / 'confirmation_lock.json')['checkpoints']
        assert locks[key]['manifest_sha256'] == locked
    seeds = plan['screen_validation_seeds'] if stage == 'mechanism' else plan['fresh_validation_seeds']
    protocol = dict(cell=cell, seed=seed, stage=stage, phase=phase, source=str(source),
        manifest_sha256=locked, ties=ties, mean_cap=float(w.config.MACHINE_MEAN_L2_CAP),
        cases=w.validation_cases('breakdown'), seeds=seeds, training_episodes_added=0,
        plan_sha256=w.sha(w.STAGE / 'plan.json'))
    if (dest / 'protocol.json').exists(): assert w.read(dest / 'protocol.json') == protocol
    else: w.atomic(dest / 'protocol.json', protocol)
    rows = []
    for index, case in enumerate(protocol['cases']):
        for instance_seed in seeds:
            path = dest / f'case_{index}_seed_{instance_seed}.json'
            if path.exists(): row = w.read(path)
            else:
                result = w.checked_episode(agents, 'breakdown', case, instance_seed)
                info = result[-1]
                row = dict(case_index=index, case=case, seed=instance_seed, ttc=result[0],
                    **{k: info[k] for k in ('done', 'independent_ttc', 'original_instance_preserved',
                        'machine_choices', 'machine_ties', 'tie_choices_changed', 'pre_mean_norm_sum',
                        'mean_norm_sum', 'pre_mean_over_one', 'scale_rounding_tie', 'tie_rule_disagreement')})
                w.atomic(path, row)
            rows.append(row)
            w.atomic(dest / 'progress.json', dict(status='running', completed=len(rows), total=30))
    mean = float(np.mean([r['ttc'] for r in rows]))
    if stage == 'mechanism' and ((cell == 'control' and ties == 'off') or (cell == 'both' and ties == 'on')):
        expected = w.read(source.parent / 'progress.json')['best_validation_ttc']
        np.testing.assert_allclose(mean, expected, rtol=0, atol=1e-7)
    assert w.sha(source / 'checkpoint_manifest.json') == locked
    w.verify(); w.atomic(dest / 'results.json', dict(status='complete', mean_ttc=mean, rows=rows, protocol=protocol))
    w.atomic(dest / 'progress.json', dict(status='complete', completed=30, total=30))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['preflight', 'unit', 'evaluate'])
    parser.add_argument('--cell', choices=list(w.CELLS))
    parser.add_argument('--seed', type=int)
    parser.add_argument('--stage', choices=['mechanism', 'confirmation'])
    parser.add_argument('--ties', choices=['on', 'off', 'saved'])
    parser.add_argument('--phase', choices=['screening', 'replication'], default='screening')
    args = parser.parse_args(); w.verify()
    if args.mode == 'unit': unit()
    elif args.mode == 'preflight': preflight()
    else: evaluation(args.cell, args.seed, args.stage, args.ties, args.phase)
