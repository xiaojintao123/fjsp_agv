"""Frozen-checkpoint admission/selection interventions, with no training.

Primary intervention: immediate admission on the COMPLETE original test grid.
Mechanism controls: first two pre-existing test seeds in EVERY case, preserving
all five transport repeats. Controls are fixed before observing their outcomes.
No checkpoint selection, test tuning, or edits to the formal comparator code.
"""
from pathlib import Path
import argparse, copy, hashlib, json, time
import numpy as np
import diagnose_v8_breakdown_ms as d

OUT = d.ROOT / 'experiments/lei_mechanism_audit_20261103'
FAMILIES = ('nominal', 'breakdown', 'rework', 'transport')
VARIANTS = ('full', 'immediate', 'rule_hold', 'rule_immediate', 'store_until_forced', 'main_scta')
BASE_HOLDING_ENV = None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_norms():
    return copy.deepcopy(d.sa.state_norm_state_dict())


def check_norms(before):
    after = d.sa.state_norm_state_dict()
    assert before.keys() == after.keys()
    for role in before:
        for key in before[role]:
            np.testing.assert_array_equal(before[role][key], after[role][key])


class FixedRule:
    """Pre-specified R1: BEWT task, SCTM machine; AGV remains SCTA.

    These are a diagnostic control, not an alternative trained Lei model.
    """
    def __init__(self, role, width=32):
        self.role, self.width = role, width
    def act(self, state, feats, deterministic=False, mask=None, critic_state=None):
        column = {'task': 0, 'machine': 2, 'agv': 1}[self.role]
        scores = np.asarray(feats)[:, column].copy()
        if mask is not None:
            scores[np.asarray(mask) <= 0] = -np.inf
        assert np.isfinite(scores).any()
        return np.zeros(self.width, dtype=np.float32), int(np.argmax(scores)), 0., 0.
    def value_only(self, state):
        return 0.


def install_probe(adapter, immediate=False):
    global BASE_HOLDING_ENV
    if BASE_HOLDING_ENV is None:
        BASE_HOLDING_ENV = adapter.HoldingEnv
    base = BASE_HOLDING_ENV
    class ProbeEnv(base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.selected_ready = 0
            self.assigned = 0
            self.pool_sum = 0
            self.pool_peak = 0
            self.release_batches = []
            self.release_ages = []
        def _release_next_task(self, job):
            if immediate:
                # Bypass only the admission override, retaining the frozen
                # physical release/precedence logic for every operation.
                return d.ShopEnv._release_next_task(self, job)
            return super()._release_next_task(job)
        def release_held(self):
            self.release_batches.append(len(self.held))
            self.release_ages.extend(self.current_time-j.arrival_time for j in self.held)
            return super().release_held()
        def step(self, action=None):
            if action is not None:
                task = self.task_pool[action[0]]
                self.selected_ready += int(self._task_ready(task['job'], task))
                self.assigned += 1
                self.pool_sum += len(self.task_pool)
                self.pool_peak = max(self.pool_peak, len(self.task_pool))
            return super().step(action)
    adapter.HoldingEnv = ProbeEnv


def run(family, variant, limit=None, control_grid=False):
    boot = time.time()
    from run_drl_comparison_v8 import verify
    verify()
    d.runner.ex.prepare()
    original = d.read(d.V8/'results'/family/'results.json')
    saved = d.read(d.STAGE/'comparison_evaluation/Lei'/family/'results.json')
    d.configure(family, original['cases'][0])
    is_main = variant == 'main_scta'
    if is_main:
        model = d.V8/'results'/family/'seed_50/best'
        agents, _ = d.load_agents(str(model))
        d.tm.ShopEnv = d.TraceEnv
        agents['agv'] = FixedRule('agv', 3)
    else:
        from evaluate_drl_comparison_v8 import load_ppo
        model = d.STAGE/'comparison/Lei'/family/'seed_50/best'
        adapter, agents, _ = load_ppo('Lei', model)
        install_probe(adapter, variant in ('immediate', 'rule_immediate'))
        if variant in ('rule_hold', 'rule_immediate'):
            agents['task'] = FixedRule('task')
            agents['machine'] = FixedRule('machine')
        if variant == 'store_until_forced':
            # Controlled extreme: learned low-level unchanged, high-level
            # always stores unless the existing feasibility mask forces release.
            original_act = agents['high'].act
            def store(state, feats, deterministic=False, mask=None, critic_state=None):
                result = original_act(state, feats, deterministic, mask, critic_state)
                index = 0 if mask[0] > 0 else 1
                return np.zeros(2, dtype=np.float32), index, 0., result[3]
            agents['high'].act = store
    from evaluate_drl_comparison_v8 import hash_path
    checkpoint_hash = hash_path(model)
    before = frozen_norms()
    # Immediate admission is the primary full-grid intervention. All controls
    # use the first TWO seeds in every case, fixed independently of outcomes.
    seeds = original['test_seeds'] if variant == 'immediate' and not control_grid else original['test_seeds'][:2]
    jobs = [(ci, si, rep) for ci in range(len(original['cases']))
            for si in range(len(seeds)) for rep in range(original['repetitions'])]
    if limit is not None:
        jobs = jobs[:limit]
    label = variant+'_control' if variant == 'immediate' and control_grid else variant
    dest = (OUT/'preflight_v3' if limit is not None else OUT)/family/label
    dest.mkdir(parents=True, exist_ok=True)
    definition = dict(family=family, variant=variant, seeds=seeds,
        cases=original['cases'], repetitions=original['repetitions'],
        checkpoint_hash=checkpoint_hash, diagnostic_source_hash=digest(__file__),
        training_episodes_added=0, preselected_control='BEWT/SCTM/SCTA',
        selection='all cases, first two existing seeds for controls; all seeds for immediate',
        limit=limit, control_grid=control_grid)
    protocol_path = dest/'protocol.json'
    if protocol_path.exists():
        assert d.read(protocol_path) == definition
    else:
        d.atomic(protocol_path, definition)
    started = time.time()
    print(f'{family} {variant} loaded in {started-boot:.2f}s, torch threads={d.torch.get_num_threads()}', flush=True)
    rows = []
    for ji, (ci, si, rep) in enumerate(jobs):
        case, seed = original['cases'][ci], seeds[si]
        path = dest/f'case_{ci:02d}_seed_{seed}_repeat_{rep}.json'
        if path.exists():
            row = d.read(path)
            assert row['checkpoint_hash'] == checkpoint_hash
            rows.append(row)
            continue
        d.configure(family, case)
        d.config.EVALUATION_FUZZY_SEED = seed + 1000000*rep
        d.sa.set_norm_training(False)
        result = d.tm.collect_episode(agents['task'], agents['machine'], agents['agv'],
            seed=seed, training=False, collect=False)
        env = d.TraceEnv.last
        assert env.done and all(j.completed and j.location == 'finished' for j in env.jobs)
        assert not getattr(env, 'held', [])
        cost = sum(j.weight*max(0., j.completion_time-j.due_date) for j in env.jobs)
        np.testing.assert_allclose(cost, result[0], rtol=0, atol=1e-7)
        # Independent pristine original job definitions (not a holding env).
        reference = d.TraceEnv(seed=seed)
        reference.reset()
        jobs0 = {j.job_id: j for j in list(reference.jobs)+list(reference.future_jobs)}
        assert {j.job_id for j in env.jobs} == jobs0.keys()
        assert env.signature == reference.signature
        def static_ops(job):
            # machine_id is the decision OUTPUT, not original instance data.
            return [{k: v for k, v in op.items() if k != 'machine_id'} for op in job.operations]
        assert all((j.arrival_time, j.due_date, j.weight, static_ops(j)) ==
                   (jobs0[j.job_id].arrival_time, jobs0[j.job_id].due_date,
                    jobs0[j.job_id].weight, static_ops(jobs0[j.job_id])) for j in env.jobs)
        main_cost = original['model_ttc_repeats'][ci][si][rep]
        lei_cost = saved['ttc_repeats'][ci][si][rep]
        if variant == 'full':
            np.testing.assert_allclose(cost, lei_cost, rtol=0, atol=1e-7)
        info = result[-1]
        row = dict(family=family, variant=variant, case_index=ci, case=case,
            seed=seed, repeat=rep, ttc=cost, main_ttc=main_cost, full_lei_ttc=lei_cost,
            done=True, completed_jobs=len(env.jobs), fingerprint=env.signature,
            original_arrivals_due_weights_operations_preserved=True,
            all_jobs_physically_finished=True, held_empty=True,
            decisions=result[1], makespan=env.current_time, agv_wait=env.agv_wait_total,
            machine_idle=env.cum_machine_idle_time,
            admission=info.get('admission'), holding_wait=info.get('holding_wait', 0.),
            stored_arrivals=info.get('stored_arrivals', 0),
            release_batches=getattr(env, 'release_batches', []),
            holding_max=max(getattr(env, 'release_ages', []), default=0.),
            ready_picks=getattr(env, 'selected_ready', None),
            assignments=getattr(env, 'assigned', None),
            pool_sum=getattr(env, 'pool_sum', None), pool_peak=getattr(env, 'pool_peak', None),
            checkpoint_hash=checkpoint_hash)
        if variant in ('immediate', 'rule_immediate'):
            assert row['holding_wait'] == 0 and row['stored_arrivals'] == 0
        check_norms(before)
        rows.append(row)
        d.atomic(path, row)
        d.atomic(dest/'progress.json', dict(status='running', completed=ji+1,
            total=len(jobs), seconds=time.time()-started))
        print(f'{family} {variant} {ji+1}/{len(jobs)} TTC={cost:.2f}', flush=True)
    check_norms(before)
    assert hash_path(model) == checkpoint_hash
    verify()
    d.atomic(dest/'results.json', dict(status='complete', schedules=len(rows),
        protocol=definition, rows=rows, frozen_normalizers=True,
        formal_core_unchanged=True, training_episodes_added=0))
    d.atomic(dest/'progress.json', dict(status='complete', completed=len(rows),
        total=len(jobs), seconds=time.time()-started))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--family', choices=FAMILIES, nargs='+', required=True)
    p.add_argument('--variant', choices=VARIANTS, nargs='+', required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--control-grid', action='store_true', help='Use first two seeds also for immediate admission')
    a = p.parse_args()
    assert not ('main_scta' in a.variant and len(a.variant) > 1), 'Main must be isolated from Lei monkey patches'
    for family in a.family:
        for variant in a.variant:
            run(family, variant, a.limit, a.control_grid)
