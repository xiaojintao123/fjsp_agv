"""Supplementary, read-only coverage and observable-input alias audit."""
import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import shutil

from .aligned_value_calibration import read, verify
from .aligned_value_features import features
from .atomic_io import atomic_json
from .paired_common import digest, fingerprint
from .runner import torch_runtime


def audit(root):
    root = Path(root).resolve()
    plan = verify(root)
    groups = defaultdict(dict)
    for path in sorted((root/'sequence').glob('*_h*_r*_c*.json')):
        row = read(path)
        groups[row['seed'], row['data_seed'], row['horizon'], row['repeat']][row['choice']] = row
    coverage = []
    for seed in [730, 731, 732, 'pooled']:
        for horizon in [4, 8, 'pooled']:
            pairs = [v for k, v in groups.items() if (seed == 'pooled' or k[0] == seed)
                     and (horizon == 'pooled' or k[2] == horizon)]
            coverage.append({'seed': seed, 'horizon': horizon, 'pairs': len(pairs),
                'same_final_schedule': sum(v[0]['schedule_sha256'] == v[1]['schedule_sha256'] for v in pairs),
                'same_post_inputs': sum(v[0]['post_g'] == v[1]['post_g'] and v[0]['post_extra'] == v[1]['post_extra'] for v in pairs),
                'nonzero_reward_delta': sum(abs(v[1]['entry_Q_MC']-v[0]['entry_Q_MC']) > 1e-8 for v in pairs)})
    aliases = [k for k, v in groups.items() if v[0]['post_g'] == v[1]['post_g']
               and v[0]['post_extra'] == v[1]['post_extra']
               and v[0]['schedule_sha256'] != v[1]['schedule_sha256']]
    torch = torch_runtime()
    from .task_segment_switch import load_models, model_hash
    from .task_work_cache import sample_task_work
    from .task_first_divergence import execute, scheduling_state_hash
    results = []
    for seed, data, horizon, repeat in aliases:
        original, opts, policies, stable = load_models(plan, seed)
        snapshot = torch.load(root/'snapshots'/f's{seed}_d{data}.pt', map_location='cpu', weights_only=False)
        post, traces = [], []
        for choice in (0, 1):
            saved = groups[seed, data, horizon, repeat][choice]
            env = deepcopy(snapshot['env'])
            torch.manual_seed(saved['sequence_rng'])
            trace = []
            for _ in range(horizon):
                env.advance()
                d = sample_task_work(policies[choice], env, False)
                trace.append({'time': env.t, 'task': d.task_id, 'workers': list(d.worker_ids)})
                execute(env, d)
            env.advance()
            g, e = features(env, plan['teams'])
            if g != saved['post_g'] or e != saved['post_extra'] or env.t != saved['post_time']:
                raise RuntimeError('Archived post-sequence input reproduction failed')
            post.append(env)
            traces.append(trace)
        fields = ('t', 'completed', 'committed', 'finish_times', 'worker_load',
                  'busy_workers', 'events', 'family_daily', 'family_active', 'family_external')
        differing = []
        detail = {}
        for field in fields:
            a, b = getattr(post[0], field), getattr(post[1], field)
            if a == b:
                continue
            differing.append(field)
            if isinstance(a, dict):
                detail[field] = [{'key': str(k), 'before': repr(a.get(k)), 'after': repr(b.get(k))}
                                 for k in sorted(set(a)|set(b), key=str) if a.get(k) != b.get(k)][:8]
            else:
                detail[field] = {'before': repr(a)[:1200], 'after': repr(b)[:1200]}
        if model_hash(original, opts, policies) != stable:
            raise RuntimeError('Read-only alias audit changed source parameters')
        results.append({'seed': seed, 'data_seed': data, 'horizon': horizon, 'repeat': repeat,
                        'post_input_reproduced': True, 'post_inputs_identical': True,
                        'scheduling_state_hashes': [scheduling_state_hash(e) for e in post],
                        'differing_environment_fields': differing, 'field_examples': detail,
                        'sampled_sequence_traces': traces, 'actors_and_Adam_unchanged': True})
    result = {'coverage': coverage, 'alias_replays': results,
              'purpose': 'Post-hoc technical diagnosis only; not fitting, selecting or validating a new model.',
              'extra_full_suffix_rollouts': 0, 'actor_optimizer_steps': 0,
              'original_gate_thresholds_unchanged': True}
    atomic_json(root/'sequence_input_coverage.json', result)
    shutil.copy2(__file__, root/'analysis_source'/Path(__file__).name)
    print({'alias_pairs': len(results), 'differing_fields': [r['differing_environment_fields'] for r in results],
           'source_sha256': digest(__file__)})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root')
    audit(p.parse_args().root)
