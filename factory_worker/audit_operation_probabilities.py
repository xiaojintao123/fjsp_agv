"""Read-only replay of every forced first action and its behavior probability."""
from copy import deepcopy
from pathlib import Path
import shutil

from .aligned_value_calibration import read, verify
from .atomic_io import atomic_json
from .paired_common import digest
from .runner import torch_runtime


def audit(root):
    root = Path(root).resolve()
    p = verify(root)
    if not (root/'complete.json').exists():
        raise RuntimeError('Wait for complete sequence coverage')
    torch = torch_runtime()
    from .operation_value_calibration import forced_sample
    from .task_segment_switch import load_models, model_hash
    count, max_policy, max_behavior = 0, 0., 0.
    for window in p['windows']:
        seed = window['seed']
        original, opts, policies, stable = load_models(p, seed)
        for case in p['cases']['test']:
            data = case['data_seed']
            snapshot = torch.load(root/'snapshots'/f's{seed}_d{data}.pt', map_location='cpu', weights_only=False)
            for horizon in p['sequence_test']['horizons']:
                for repeat in range(p['sequence_test']['paired_repeats']):
                    for choice in (0, 1):
                        r = read(root/'sequence'/f's{seed}_d{data}_h{horizon}_r{repeat}_c{choice}.json')
                        env = deepcopy(snapshot['env'])
                        torch.manual_seed(r['sequence_rng'])
                        task = snapshot['selection']['old_task' if choice == 0 else 'new_task']
                        d = forced_sample(policies[choice], env, task)
                        first = r['sequence_trace'][0]
                        if d.task_id != first['task'] or list(d.worker_ids) != first['workers']:
                            raise RuntimeError('Forced action/conditional crew does not reproduce')
                        max_policy = max(max_policy, abs(first['policy_log_probability']-d.old_log_probability))
                        max_behavior = max(max_behavior, abs(first['behavior_log_probability']-d.old_crew_log_probability))
                        if any(s['forced_task'] or s['behavior_log_probability'] != s['policy_log_probability']
                               for s in r['sequence_trace'][1:]):
                            raise RuntimeError('Remaining sequence sampling semantics differ')
                        count += 1
        if model_hash(original, opts, policies) != stable:
            raise RuntimeError('Read-only probability audit changed source models')
    if count != 384 or max(max_policy, max_behavior) > 3e-6:
        raise RuntimeError('Incomplete/incorrect forced behavior replay')
    receipt = {'passed': True, 'forced_first_actions_and_crews_reproduced': count,
               'original_policy_log_probability_error': max_policy,
               'forced_behavior_crew_only_log_probability_error': max_behavior,
               'all_remaining_sequence_actions_use_natural_policy_probability': True,
               'actors_originalcritics_and_Adam_unchanged': True,
               'extra_full_suffix_rollouts': 0, 'actor_optimizer_steps': 0,
               'forced_traces_never_used_for_PPO': True}
    atomic_json(root/'forced_behavior_audit.json', receipt)
    archived = root/'analysis_source'
    archived.mkdir(exist_ok=True)
    shutil.copy2(__file__, archived/Path(__file__).name)
    manifest = read(root/'report_manifest.json')
    manifest['supplementary_audit'] = {'forced_behavior_audit.json': digest(root/'forced_behavior_audit.json'),
                                      'analysis_source/'+Path(__file__).name: digest(archived/Path(__file__).name)}
    manifest['raw_result_sha256'] = {str(f.relative_to(root)): digest(f)
        for folder in ('native', 'sequence') for f in sorted((root/folder).iterdir()) if f.is_file()}
    atomic_json(root/'report_manifest.json', manifest)
    print(receipt)


if __name__ == '__main__':
    import sys
    audit(sys.argv[1])
