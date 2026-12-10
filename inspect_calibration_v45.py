"""Exploratory heldout error decomposition; no refits or admission changes."""
import numpy as np
import torch
import observable_baseline_v45 as c
import stage_credit_worker_v43 as old


def main():
    plan = c.verify(); selections = c.read(c.STAGE / 'head_selection_lock.json')
    rows = []
    for family in plan['families']:
        for seed in c.SEEDS:
            selection = selections[f'{family}_{seed}']
            checkpoint = torch.load(selection['selected_path'], map_location='cpu', weights_only=False)
            norm = checkpoint['norm']
            for job in [j for j in plan['jobs'] if j['seed'] == seed and j['split'] == 'test']:
                data = torch.load(job['path'], map_location='cpu', weights_only=False)
                p = np.load(c.STAGE / 'heads' / f'{family}_{seed}' / f"test_case_{job['case_index']}_selected.npz")
                target, prediction = p['target_raw'], p['prediction_raw']
                native_mse = np.mean((target - data['affine']['mu_raw'])**2)
                error = prediction - target
                z = (data['x'] - norm['x_mean']) / norm['x_std']
                snapshot = old.load(c.STAGE / 'roots' / c.key(seed, job['case_index']) / 'snapshot.pkl')
                md, td = len(snapshot['machine_state']), len(snapshot['critic_state'])
                def label(i):
                    if i < md: return f'machine_state[{i}]'
                    if i < md + td: return f'task_state[{i-md}]'
                    if i < md + td + 32: return f'candidate_pooled[{i-md-td}]'
                    return ['valid_count', 'normalization_count', 'critic_value_over_PopArt', 'log_PopArt'][i-md-td-32]
                outliers = np.argsort(np.abs(z).mean(0))[-5:][::-1]
                rows.append(dict(family=family, seed=seed, case_index=job['case_index'],
                    total_MSE_ratio=float(np.mean(error**2)/native_mse),
                    squared_episode_mean_error_ratio=float(error.mean()**2/native_mse),
                    within_episode_error_variance_ratio=float(error.var()/native_mse),
                    signed_episode_mean_error_in_native_sd=float(error.mean()/np.sqrt(native_mse)),
                    feature_fraction_abs_z_gt3=float(np.mean(np.abs(z)>3)),
                    feature_fraction_abs_z_gt10=float(np.mean(np.abs(z)>10)),
                    largest_mean_abs_standardized_inputs=[dict(feature=label(int(i)),mean_abs_z=float(np.abs(z[:,i]).mean())) for i in outliers]))
    groups = []
    for family in plan['families']:
        for seed in c.SEEDS:
            rr = [r for r in rows if r['family'] == family and r['seed'] == seed]
            groups.append(dict(family=family, seed=seed,
                MSE_ratio=float(np.mean([r['total_MSE_ratio'] for r in rr])),
                squared_episode_mean_error_ratio=float(np.mean([r['squared_episode_mean_error_ratio'] for r in rr])),
                within_episode_error_variance_ratio=float(np.mean([r['within_episode_error_variance_ratio'] for r in rr])),
                input_clip_fraction=float(np.mean([r['feature_fraction_abs_z_gt10'] for r in rr])),
                input_abs_z_gt3_fraction=float(np.mean([r['feature_fraction_abs_z_gt3'] for r in rr]))))
    c.atomic(c.STAGE / 'exploratory_calibration.json', dict(status='exploratory_only', groups=groups, rows=rows,
        selection_or_admission_changed=False, auxiliary_refits=0,
        warning='episode mean errors use heldout outcomes for diagnosis only; not an available deployable correction; input outliers do not prove causal origin'))
    print(c.json.dumps(groups, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
