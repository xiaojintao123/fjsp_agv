"""Instance-disjoint auxiliary regression and frozen score-variance analysis."""
import argparse
import copy
import math
import time

import observable_baseline_v45 as c

np, torch = c.np, c.torch
torch.set_num_threads(1)


class Head(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(dim, 64), torch.nn.SiLU(),
            torch.nn.Linear(64, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1))
        torch.nn.init.zeros_(self.net[-1].weight); torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def load(job):
    data = torch.load(job['path'], map_location='cpu', weights_only=False)
    assert data['job'] == job and data['plan_sha256'] == c.sha(c.STAGE / 'plan.json')
    assert c.sha(job['path']) == c.read(c.Path(job['path']).with_suffix('.json'))['data_sha256']
    return data


def concatenate(groups):
    xs = np.concatenate([g['x'] for g in groups]).astype(np.float32)
    ys = np.concatenate([g['y'] for g in groups]).astype(np.float32)
    weights = np.concatenate([np.full(len(g['y']), len(ys) / (len(groups) * len(g['y']))) for g in groups]).astype(np.float32)
    return xs, ys, weights


def predict(model, x, norm):
    with torch.no_grad():
        xt = torch.as_tensor(np.clip((x - norm['x_mean']) / norm['x_std'], -10, 10), dtype=torch.float32)
        return model(xt).double().numpy() * norm['y_std'] + norm['y_mean']


def mse(model, groups, norm):
    return float(np.mean([np.mean((predict(model, g['x'], norm) - g['y'])**2) for g in groups]))


def fit():
    plan = c.verify()
    # Loading labels is restricted to training/validation during all head fitting.
    # Test files are first opened after all six immutable selections are written.
    trainval = {j['path']: load(j) for j in plan['jobs'] if j['split'] != 'test'}
    selected = {}
    for fi, family in enumerate(plan['families']):
        for seed in c.SEEDS:
            folder = c.STAGE / 'heads' / f'{family}_{seed}'; folder.mkdir(exist_ok=True)
            if (folder / 'selection.json').exists():
                selected[f'{family}_{seed}'] = c.read(folder / 'selection.json'); continue
            permitted = [seed] if family == 'per_source' else [s for s in c.SEEDS if s != seed]
            training = [trainval[j['path']] for j in plan['jobs'] if j['split'] == 'train' and j['seed'] in permitted]
            validation = [trainval[j['path']] for j in plan['jobs'] if j['split'] == 'validation' and j['seed'] in permitted]
            assert all(g['job']['seed'] != seed for g in training + validation) if family == 'leave_seed_out' else True
            train_ids = {g['job']['instance_seed'] for g in training}
            validation_ids = {g['job']['instance_seed'] for g in validation}
            assert not train_ids & validation_ids
            x, y, weights = concatenate(training)
            norm = dict(x_mean=x.mean(0), x_std=np.maximum(x.std(0), 1e-5),
                y_mean=float(y.mean()), y_std=max(float(y.std()), 1e-5))
            xt = torch.as_tensor(np.clip((x - norm['x_mean']) / norm['x_std'], -10, 10), dtype=torch.float32)
            yt = torch.as_tensor((y - norm['y_mean']) / norm['y_std'], dtype=torch.float32)
            wt = torch.as_tensor(weights, dtype=torch.float32)
            torch.manual_seed(450045 + 1000 * fi + seed)
            model = Head(x.shape[1]); opt = torch.optim.Adam(model.parameters(), lr=.001)
            generator = torch.Generator().manual_seed(450145 + 1000 * fi + seed)
            curve, steps, best = [], 0, None
            for epoch in range(31):
                if epoch:
                    permutation = torch.randperm(len(x), generator=generator)
                    for begin in range(0, len(x), 512):
                        idx = permutation[begin:begin + 512]
                        loss = ((model(xt[idx]) - yt[idx]).square() * wt[idx]).mean()
                        assert torch.isfinite(loss)
                        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
                if epoch % 5 == 0:
                    score = mse(model, validation, norm)
                    row = dict(epoch=epoch, validation_equal_instance_MSE=score,
                        training_equal_instance_MSE=mse(model, training, norm), auxiliary_optimizer_steps=steps)
                    curve.append(row)
                    torch.save(dict(state=copy.deepcopy(model.state_dict()), norm=norm, record=row,
                        family=family, heldout_seed=seed, constant_label_prediction=norm['y_mean']), folder / f'epoch_{epoch}.pth')
                    if best is None or score < best['validation_equal_instance_MSE']: best = row
                    c.atomic(folder / 'curve.json', curve)
                    print(family, seed, epoch, 'val MSE', round(score, 6), flush=True)
            selection = dict(family=family, heldout_seed=seed, selected_epoch=best['epoch'],
                selected_path=str(folder / f"epoch_{best['epoch']}.pth"), final_path=str(folder / 'epoch_30.pth'),
                selected_sha256=c.sha(folder / f"epoch_{best['epoch']}.pth"), final_sha256=c.sha(folder / 'epoch_30.pth'),
                validation_MSE=best['validation_equal_instance_MSE'], auxiliary_optimizer_steps=steps,
                training_instances=[g['job'] for g in training], validation_instances=[g['job'] for g in validation],
                test_used_in_fitting_or_selection=False, plan_sha256=c.sha(c.STAGE / 'plan.json'))
            c.atomic(folder / 'selection.json', selection); selected[f'{family}_{seed}'] = selection
    c.atomic(c.STAGE / 'head_selection_lock.json', selected)
    tests = [load(j) for j in plan['jobs'] if j['split'] == 'test']
    assert {g['job']['instance_seed'] for g in tests}.isdisjoint({g['job']['instance_seed'] for g in trainval.values()})
    rows, heads = [], {}
    for name, selection in selected.items():
        heads[name] = {}
        for endpoint, checkpoint in [('selected', selection['selected_path']), ('final', selection['final_path'])]:
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            head = Head(len(saved['norm']['x_mean'])); head.load_state_dict(saved['state']); head.eval()
            for p in head.parameters(): p.requires_grad_(False)
            heads[name][endpoint] = head, saved['norm']
            for g in [g for g in tests if g['job']['seed'] == selection['heldout_seed']]:
                prediction = predict(head, g['x'], saved['norm'])
                affine = g['affine']; scale = affine['popart_scale']
                target = g['raw_gae']; predicted_raw = prediction * scale
                native_mse = float(np.mean((target - affine['mu_raw'])**2))
                learned_mse = float(np.mean((target - predicted_raw)**2))
                const_mse = float(np.mean((target - saved['norm']['y_mean'] * scale)**2))
                rows.append(dict(family=selection['family'], seed=selection['heldout_seed'],
                    case_index=g['job']['case_index'], endpoint=endpoint, rows=len(prediction),
                    native_MSE=native_mse, learned_MSE=learned_mse, constant_MSE=const_mse,
                    learned_to_native_ratio=learned_mse / max(native_mse, 1e-20),
                    learned_to_constant_ratio=learned_mse / max(const_mse, 1e-20)))
                predpath = c.STAGE / 'heads' / name / f"test_case_{g['job']['case_index']}_{endpoint}.npz"
                np.savez_compressed(predpath, prediction_raw=predicted_raw, target_raw=target,
                    decision_indices=g['decision_indices'])
    c.atomic(c.STAGE / 'predictive_results.json', rows)
    # Frozen predictor inference for all new roots, before any new continuations.
    import stage_credit_worker_v43 as old
    root_lock = {}
    max_affine_error = 0.
    for seed in c.SEEDS:
        for ci in range(6):
            name = c.key(seed, ci); root = c.STAGE / 'roots' / name
            s = old.load(root / 'snapshot.pkl'); descriptor = c.read(root / 'descriptor.json'); affine = descriptor['affine']
            predictions = {}
            for family in plan['families']:
                predictions[family] = {}
                for endpoint in ('selected', 'final'):
                    head, norm = heads[f'{family}_{seed}'][endpoint]
                    raw = float(predict(head, s['x'][None], norm)[0] * affine['popart_scale'])
                    offset = (raw - affine['mu_raw']) / affine['sd_raw']
                    predictions[family][endpoint] = dict(raw=raw, offset=offset,
                        constant_offset=(norm['y_mean'] * affine['popart_scale'] - affine['mu_raw']) / affine['sd_raw'])
                    # Detachment and coordinate conversion are checked without actor updates.
                    sample_A = torch.tensor([-100., 0., 100.], dtype=torch.float64)
                    native = (sample_A - affine['mu_raw']) / affine['sd_raw']
                    corrected = native - torch.tensor(offset).double().detach()
                    direct = (sample_A - raw) / affine['sd_raw']
                    error = float((corrected - direct).abs().max())
                    max_affine_error = max(max_affine_error, error)
                    assert error < 1e-5
            c.atomic(root / 'predictions.json', predictions)
            root_lock[name] = {file: c.sha(root / file) for file in ('snapshot.pkl', 'descriptor.json', 'scores.npz', 'predictions.json')}
    c.atomic(c.STAGE / 'prediction_lock.json', dict(roots=root_lock,
        head_selection_sha256=c.sha(c.STAGE / 'head_selection_lock.json'), predictive_results_sha256=c.sha(c.STAGE / 'predictive_results.json'),
        heads_locked_before_fresh_continuations=True, max_affine_mapping_error=max_affine_error,
        PPO_optimizer_steps=0, auxiliary_optimizer_steps=sum(s['auxiliary_optimizer_steps'] for s in selected.values()),
        plan_sha256=c.sha(c.STAGE / 'plan.json')))
    c.verify()


def variance(z, pi, scores, offset):
    corrected = z - offset
    gradients = pi @ (scores * corrected.mean(1)[:, None])
    second = float(np.sum(pi * (scores * scores).sum(1) * (corrected * corrected).mean(1)))
    return second - float(gradients @ gradients), gradients


def analyze():
    plan = c.verify(); lock = c.read(c.STAGE / 'prediction_lock.json')
    assert c.sha(c.STAGE / 'head_selection_lock.json') == lock['head_selection_sha256']
    predictive = c.read(c.STAGE / 'predictive_results.json'); results = []
    import stage_credit_worker_v43 as old
    root_rows = []
    fresh_count, gradient_error, unscaled_gradient_error, algebra_error = 0, 0., 0., 0.
    for seed in c.SEEDS:
        for ci in range(6):
            name = c.key(seed, ci); root = c.STAGE / 'roots' / name; dest = c.STAGE / 'continuations' / name
            descriptor = c.read(root / 'descriptor.json'); pred = c.read(root / 'predictions.json')
            for file, digest in lock['roots'][name].items(): assert c.sha(root / file) == digest
            assert c.read(dest / 'bridge.json')['status'] == 'passed'
            data = np.load(root / 'scores.npz'); pi, scores = data['pi'], data['scores']
            raw = []
            for mid in descriptor['machine_ids']:
                streams = []
                for r in range(8):
                    row = old.read_compressed(dest / f'm{mid}_r{r}.json.gz'); fresh_count += 1
                    assert row['state_sha256'] == descriptor['sha256'] and row['current_AGV_recomputed_after_machine']
                    assert row['policy_seed'] == 45000000 + seed * 100000 + ci * 1000 + r
                    assert row['outcome']['done'] and row['outcome']['ttc'] == row['outcome']['independent_ttc']
                    streams.append(row['outcome']['suffix_machine_gae'])
                raw.append(streams)
            raw = np.asarray(raw); affine = descriptor['affine']; z = (raw - affine['mu_raw']) / affine['sd_raw']
            native, g0 = variance(z, pi, scores, 0.)
            oracle = []
            for train, test in [(slice(0, 4), slice(4, 8)), (slice(4, 8), slice(0, 4))]:
                offset = float(pi @ z[:, train].mean(1))
                v, _ = variance(z[:, test], pi, scores, offset); n, _ = variance(z[:, test], pi, scores, 0.)
                oracle.append(dict(native=n, conditional=v))
            for family in plan['families']:
                for endpoint in ('selected', 'final'):
                    p = pred[family][endpoint]; learned, g1 = variance(z, pi, scores, p['offset'])
                    const, _ = variance(z, pi, scores, p['constant_offset'])
                    delta = g1 - g0
                    old_relative = float(np.linalg.norm(delta) / max(1., np.linalg.norm(g0)))
                    # A near-zero expected gradient is an ill-conditioned error
                    # denominator. Check the exact forward residual caused by
                    # finite-precision sum(pi*score), then its score-scale size.
                    score_rms = math.sqrt(float(pi @ (scores * scores).sum(1)))
                    numeric_scale = max(1., np.linalg.norm(g0), abs(p['offset']) * score_rms)
                    relative = float(np.linalg.norm(delta) / numeric_scale)
                    algebra = float(np.linalg.norm(delta + p['offset'] * (pi @ scores)) / numeric_scale)
                    gradient_error = max(gradient_error, relative)
                    unscaled_gradient_error = max(unscaled_gradient_error, old_relative)
                    algebra_error = max(algebra_error, algebra)
                    assert relative < 1e-5 and algebra < 1e-12
                    # Finite-MC correction adds the same covariance-of-mean term
                    # to all scalar baselines, so also report this sensitivity.
                    per_stream_gradient = np.einsum('k,kp,kr->rp', pi, scores, z)
                    correction = float(np.var(per_stream_gradient, axis=0, ddof=1).sum() / 8)
                    root_rows.append(dict(seed=seed, case_index=ci, family=family, endpoint=endpoint,
                        native_variance=native, learned_variance=learned, constant_variance=const,
                        variance_ratio=learned / max(native, 1e-20), MC_bias_correction=correction,
                        learned_offset=p['offset'], sampled_conditional_mean=float(pi @ z.mean(1)),
                        machine_count=len(pi), gradient_relative_error=relative,
                        gradient_unscaled_relative_error=old_relative, gradient_forward_algebra_error=algebra, oracle=oracle))
    for family in plan['families']:
        for endpoint in ('selected', 'final'):
            pp = [r for r in predictive if r['family'] == family and r['endpoint'] == endpoint]
            vv = [r for r in root_rows if r['family'] == family and r['endpoint'] == endpoint]
            # Equal-instance ratios keep large-return source410 from dominating
            # the learnability gate. Variance retains the preregistered ratio sums.
            p_ratio = float(np.mean([r['learned_to_native_ratio'] for r in pp]))
            p_seed = {str(s): float(np.mean([r['learned_to_native_ratio'] for r in pp if r['seed'] == s])) for s in c.SEEDS}
            def ratio(rows, corrected=False):
                add = (lambda r: r['MC_bias_correction']) if corrected else (lambda r: 0.)
                return sum(r['learned_variance'] + add(r) for r in rows) / max(sum(r['native_variance'] + add(r) for r in rows), 1e-20)
            v_ratio = ratio(vv); v_seed = {str(s): ratio([r for r in vv if r['seed'] == s]) for s in c.SEEDS}
            v_case = {str(ci): ratio([r for r in vv if r['case_index'] == ci]) for ci in range(6)}
            predictive_gate = p_ratio <= .9 and sum(v < 1 for v in p_seed.values()) >= 2 and max(p_seed.values()) <= 1.05
            variance_gate = v_ratio <= .8 and sum(v < 1 for v in v_seed.values()) >= 2 and max(v_seed.values()) <= 1.05 and sum(v < 1 for v in v_case.values()) >= 4
            rng = np.random.default_rng(450045)
            bootstrap = []
            for _ in range(2000):
                sampled = [vv[6 * si + ci] for si in range(3) for ci in rng.integers(0, 6, size=6)]
                bootstrap.append(ratio(sampled))
            results.append(dict(family=family, endpoint=endpoint, predictive_equal_instance_MSE_ratio=p_ratio,
                predictive_seed_ratios=p_seed, predictive_gate=bool(predictive_gate), gradient_variance_ratio=v_ratio,
                variance_seed_ratios=v_seed, variance_case_ratios=v_case, variance_gate=bool(variance_gate),
                finite_MC_corrected_ratio=ratio(vv, True),
                case_cluster_bootstrap95=np.quantile(bootstrap, [.025, .975]).tolist(),
                gate_pass=bool(predictive_gate and variance_gate)))
    admit = all(r['gate_pass'] for r in results if r['endpoint'] == 'selected')
    summary = dict(status='complete', source_seeds=list(c.SEEDS), frozen_collection_schedules=72,
        heldout_whole_instances=18, roots=18, bridge_replays=18, fresh_continuations=fresh_count, future_streams_per_machine=8,
        auxiliary_heads=6, auxiliary_optimizer_steps=lock['auxiliary_optimizer_steps'], PPO_optimizer_steps=0,
        predictive_rows=predictive, comparisons=results, paired_short_training_admissible=admit,
        paired_short_training_started=False, formal_models_replaced=False, max_gradient_relative_error=gradient_error,
        max_gradient_unscaled_relative_error=unscaled_gradient_error, max_gradient_forward_algebra_error=algebra_error,
        max_affine_mapping_error=lock['max_affine_mapping_error'], plan_sha256=c.sha(c.STAGE / 'plan.json'),
        interpretation='learnability and score-variance feasibility only; no scheduler training gain, TTC gain or Lei superiority established',
        next_direction='separately preregister paired PPO pilot and native affine/cache integration' if admit else
            'do not start paired PPO; diagnose unseen prediction/calibration and per-seed noise generalization before changes')
    c.atomic(c.STAGE / 'root_variance_results.json', root_rows); c.atomic(c.STAGE / 'summary.json', summary)
    lines = ['# 可观测条件基线泛化验证 v45', '',
        '完成72次冻结策略数据采集、6个离线辅助头、18个未见实例/根状态、18次原后缀精确桥接，以及'+str(fresh_count)+'次全新续跑。调度actor、critic、原优化器与正式模型均未更新。', '',
        '| 家族 | 口径 | 未见实例MSE比 | 梯度方差比 | 预测门槛 | 方差门槛 |',
        '|---|---|---:|---:|---|---|']
    for r in results:
        lines.append(f"| {r['family']} | {r['endpoint']} | {r['predictive_equal_instance_MSE_ratio']:.4f} | {r['gradient_variance_ratio']:.4f} | {r['predictive_gate']} | {r['variance_gate']} |")
    lines += ['', '比值小于1表示优于原生零偏移。MSE按完整测试实例等权，方差为18根trace方差之和的比。第30轮与验证选模结果全部保留。', '']
    for r in results:
        lines += [f"## {r['family']} / {r['endpoint']}", '',
            '预测MSE各策略seed比值：'+json_dump(r['predictive_seed_ratios']),
            '梯度方差各策略seed比值：'+json_dump(r['variance_seed_ratios']),
            '六工况梯度方差比值：'+json_dump(r['variance_case_ratios']),
            '有限MC修正后比值：'+str(r['finite_MC_corrected_ratio']),
            '病例聚类bootstrap区间（不代表训练seed总体不确定性）：'+str(r['case_cluster_bootstrap95']), '']
    lines += ['## 决策与限制', '', '满足进入单独配对短训登记的离线门槛：'+str(admit)+'。本轮没有启动短训。',
        '输入在机器采样前缓存，候选统计对排列不敏感；测试实例和留出策略seed不进入拟合/标准化/选模。原始GAE标签允许使用未来轨迹，预测输入禁止未来信息、已选机器和当前AGV动作。',
        '主方差检验使用固定根、机器动作与8条未来策略随机流；AGV正常响应机器。完整score均值恒等式和仿射映射通过数值核对。它不是含裁剪、多epoch、熵和Adam的PPO收益保证。',
        '72次是冻结策略数据采集排程，6个辅助预测头进行了'+str(lock['auxiliary_optimizer_steps'])+'步Adam；新增调度PPO训练与优化器步均为0。',
        '本轮不能说明TTC改善，也不能说明超过Lei；任何后续PPO集成都需要另行锁定单因素预算及行为缓存/更新尺度一致性。', '',
        '完整计划与结果：'+str(c.STAGE)]
    c.REPORT.write_text('\n\n'.join(lines), encoding='utf8')
    (c.STAGE / 'research/findings.md').write_text('\n'.join(lines), encoding='utf8')
    (c.STAGE / 'research/research-state.yaml').write_text('phase: complete\nPPO_training_started: false\npaired_short_training_admissible: '+str(admit).lower()+'\n', encoding='utf8')
    with (c.STAGE / 'research/research-log.md').open('a', encoding='utf8') as stream:
        stream.write('\nCompleted frozen collection, auxiliary fits, unseen tests, exact bridges and fixed8 fresh streams. Retained selected/final/all endpoints.\n')
    manifest = {str(p.relative_to(c.STAGE)): c.sha(p) for p in c.STAGE.rglob('*')
        if p.is_file() and '.git' not in p.parts and not p.name.endswith(('.out', '.err', '.tmp'))
        and p.name not in ('result_manifest.json', 'queue.json') and 'progress' not in p.parts}
    c.atomic(c.STAGE / 'result_manifest.json', dict(files=manifest, summary_sha256=c.sha(c.STAGE / 'summary.json')))
    c.verify()
    print('COMPLETE', json_dump(results), 'admit', admit, flush=True)


def json_dump(value):
    return c.json.dumps(value, ensure_ascii=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('command', choices=['fit', 'analyze'])
    args = ap.parse_args()
    fit() if args.command == 'fit' else analyze()
