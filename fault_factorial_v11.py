"""Fault-only 2x2 decomposition on the frozen v10 learning implementation."""
from pathlib import Path
import copy
import json
import reference_screen_v10 as old

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / 'experiments/fault_factorial_20261103'
tm, sa, config, np, torch = old.tm, old.sa, old.config, old.np, old.torch
ex, configure, ProblemCycle = old.ex, old.configure, old.ProblemCycle
read, atomic, sha = old.read, old.atomic, old.sha
verify_checkpoint_bundle = old.verify_checkpoint_bundle
CELLS = dict(control=(False, False), cap_only=(True, False),
             tie_only=(False, True), both=(True, True), baseline=(False, False))
FACTORS = ('control', 'cap_only', 'tie_only', 'both')
PROFILE = {cell: 'fault_factorial_v11_' + cell for cell in CELLS}


def verify():
    old.verify()
    manifest = STAGE / 'implementation_hashes.json'
    if manifest.exists():
        for name, expected in read(manifest).items():
            assert sha(ROOT / name) == expected, name
    plan = STAGE / 'plan_lock.json'
    if plan.exists():
        assert sha(STAGE / 'plan.json') == read(plan)['sha256']
        for rel, expected in read(STAGE / 'plan.json')['locked_input_checkpoints'].items():
            assert sha(ROOT / rel / 'checkpoint_manifest.json') == expected, rel


def prepare(cell, agents=None):
    cap, ties = CELLS[cell]
    old.prepare('baseline' if cell == 'baseline' else 'reference_relu', agents)
    config.OPT_PROFILE = PROFILE[cell]
    config.MACHINE_MEAN_L2_CAP = float(cap)
    config.MACHINE_TIE_POLICY = 'learned_pdr' if ties else 'first'
    config.IMPLEMENTATION_REVISION = 'fault_factorial_v11'
    if agents:
        for role, agent in agents.items():
            agent.actor.mean_l2_cap = float(cap) if role == 'machine' else 0.
    return dict(CELL=cell, OPT_PROFILE=config.OPT_PROFILE,
        MACHINE_MEAN_L2_CAP=config.MACHINE_MEAN_L2_CAP,
        MACHINE_TIE_POLICY=config.MACHINE_TIE_POLICY,
        MACHINE_ORTHOGONAL=config.MACHINE_ORTHOGONAL,
        MACHINE_ACTIVATION=config.MACHINE_ACTIVATION,
        MACHINE_ADAM_EPS=config.MACHINE_ADAM_EPS,
        MACHINE_ACTIVE_ADV_NORM=config.MACHINE_ACTIVE_ADV_NORM,
        IMPLEMENTATION_REVISION=config.IMPLEMENTATION_REVISION,
        SOURCE_HASH=ex.core_hash(),
        PLAN_SHA256=sha(STAGE / 'plan.json'),
        WRAPPER_MANIFEST_SHA256=sha(STAGE / 'implementation_hashes.json'))


def validation_cases(family):
    assert family == 'breakdown'
    return old.test_cases(family)


def folder(cell, seed, checkpoint='best', phase='screening'):
    if phase == 'screening' and seed in (81, 82) and cell in ('control', 'both', 'baseline'):
        profile = dict(control='reference_relu', both='reference_explore', baseline='baseline')[cell]
        return old.STAGE / 'pilot' / profile / 'breakdown' / f'seed_{seed}' / checkpoint
    return STAGE / ('training' if phase == 'screening' else 'replication') / cell / 'breakdown' / f'seed_{seed}' / checkpoint


def load_model(path, cell):
    old.prepare('reference_relu')
    agents, _ = old.load_agents(str(path))
    cap, ties = CELLS[cell]
    cal = read(Path(path) / 'caliber.json')
    assert cal['MACHINE_MEAN_L2_CAP'] == float(cap)
    assert cal['MACHINE_TIE_POLICY'] == ('learned_pdr' if ties else 'first')
    assert cal['MACHINE_ORTHOGONAL'] == (cell != 'baseline')
    assert cal['MACHINE_ACTIVE_ADV_NORM'] == (cell != 'baseline')
    assert cal['MACHINE_ACTIVATION'] == 'relu'
    assert cal['MACHINE_ADAM_EPS'] == (1e-8 if cell == 'baseline' else 1e-5)
    for role, agent in agents.items():
        agent.critic.load_state_dict(torch.load(Path(path) / f'{role}_critic.pth', map_location='cpu', weights_only=True))
        saved = torch.load(Path(path) / f'{role}_training.pth', map_location='cpu', weights_only=False)
        agent.popart.rms.__dict__.update(saved['popart'])
        agent.noise = saved['noise']
    return agents


def traced_act(self, state, feats, deterministic=False, mask=None, critic_state=None):
    result = old.ORIGINAL_ACT(self, state, feats, deterministic, mask, critic_state)
    env = old.CheckedEnv.last
    if self.name != 'machine' or env is None:
        return result
    raw = torch.as_tensor(result[0]).unsqueeze(0)
    f, m = self._feats_tensor(feats, mask)
    with torch.no_grad():
        scores = tm.candidate_logits('machine', raw, f, m, self.logit_scale)[0]
        canonical = tm.candidate_logits('machine', raw, f, m, 1.)[0]
        expected = int(tm.select_candidate_indices('machine', raw, f, m, self.logit_scale).item())
        pre_mean = self.actor.net(torch.as_tensor(state, dtype=torch.float32)[None])
        mean, std = self.actor(torch.as_tensor(state, dtype=torch.float32)[None])
    chosen = result[1]
    assert bool(torch.isfinite(raw).all()) and bool(m[0, chosen] > 0)
    assert chosen == expected and bool(scores[chosen] == scores.max())
    assert bool(torch.all(std == 1))
    env.machine_choices += 1
    env.machine_ties += int(torch.sum((scores == scores.max()) & (m[0] > 0)) > 1)
    env.tie_choices_changed += int(chosen != int(scores.argmax().item()))
    values = dict(pre_mean_norm_sum=float(pre_mean.norm()), mean_norm_sum=float(mean.norm()),
        pre_mean_over_one=int(float(pre_mean.norm()) > 1),
        scale_rounding_tie=int(bool(canonical[chosen] < canonical.max())),
        tie_rule_disagreement=0)
    top = (scores == scores.max()) & (m[0] > 0)
    secondary = (f[0, :, :3] * raw[0, :3]).sum(-1)
    learned = int(secondary.masked_fill(~top, -torch.inf).argmax().item())
    values['tie_rule_disagreement'] = int(learned != int(scores.argmax().item()))
    for key, value in values.items():
        setattr(env, key, getattr(env, key, 0) + value)
    return result


def checked_episode(agents, family, case, seed, training=False, collect=False):
    old.traced_act = traced_act
    result = old.checked_episode(agents, family, case, seed, training=training, collect=collect)
    env = old.CheckedEnv.last
    for key in ('pre_mean_norm_sum', 'mean_norm_sum', 'pre_mean_over_one',
                'scale_rounding_tie', 'tie_rule_disagreement'):
        result[-1][key] = getattr(env, key, 0)
    return result


def evaluate(agents, seeds):
    rows = []
    for index, case in enumerate(validation_cases('breakdown')):
        for seed in seeds:
            result = checked_episode(agents, 'breakdown', case, seed)
            info = result[-1]
            rows.append(dict(case_index=index, case=case, seed=seed, ttc=result[0], decisions=result[1],
                **{k: info[k] for k in ('done', 'independent_ttc', 'original_instance_preserved',
                    'machine_choices', 'machine_ties', 'tie_choices_changed', 'pre_mean_norm_sum',
                    'mean_norm_sum', 'pre_mean_over_one', 'scale_rounding_tie', 'tie_rule_disagreement')}))
    return dict(mean_ttc=float(np.mean([r['ttc'] for r in rows])), rows=rows)
