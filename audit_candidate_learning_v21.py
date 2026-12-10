"""Read-only paired physical-state/input and policy-gradient diagnostics.

No shop action intervention, optimizer step, model selection, or baseline change.
Use separate processes for the main and Lei module graphs.
"""
from pathlib import Path
import argparse
import copy
import gc
import hashlib
import json
import math
import random
import statistics as stat
import time

import audit_rule_guidance_v19 as prior

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / 'experiments/candidate_learning_audit_20261111'
ROLES = ('task', 'machine')


def write(p, data):
    prior.write(p, data)


def init():
    import paired_lei_common_v16 as lock
    lock.verify()
    models = {k: v for k, v in prior.read(lock.STAGE / 'evaluation_lock.json')['models'].items()
              if k.endswith('/selected') and k.split('/')[0] in ('A', 'Lei')}
    plan = dict(schema=1, purpose='paired physical-state candidate-information and learning-path audit',
                methods=['A', 'Lei'], seeds=[84, 85, 86], models=models,
                capture_training_seed=84, instance_seed=80000,
                cases=[dict(jnew=150, Ag=.025), dict(jnew=150, Ag=.05)],
                roles=list(ROLES), snapshots_per_role_case_origin=120,
                snapshot_sampling='independent local reservoir RNG; all choices remain original',
                gaussian_samples_per_snapshot=256, cached_gradient_samples_per_role=64,
                new_shop_schedules=4, new_training_episodes=0, optimizer_steps=0,
                comparison='each frozen model uses its own normalizer on identical raw observations and candidate rows',
                candidate_intervention='within-valid-row circular permutation of one feature column at a time; inference only',
                no_selection_or_retraining_gate=True,
                caveats=['snapshots come from two seed84 policies, not all seed-specific on-policy distributions',
                         'feature interventions hold summary state fixed and can be physically inconsistent',
                         'input sensitivity and gradients are not causal TTC or retraining effects',
                         'Gaussian decoded entropy is Monte Carlo; Lei categorical entropy is exact',
                         'original authors did not disclose the Lei candidate encoder'],
                dependencies={name: prior.sha(ROOT / name) for name in
                              ('audit_rule_guidance_v19.py', 'paired_lei_common_v16.py', 'v8_lei_adapter.py')},
                script_sha256=prior.sha(__file__))
    STAGE.mkdir(parents=True, exist_ok=True)
    if (STAGE / 'plan.json').exists():
        assert prior.read(STAGE / 'plan.json') == plan
    else:
        write(STAGE / 'plan.json', plan)
        write(STAGE / 'plan_lock.json', dict(sha256=prior.sha(STAGE / 'plan.json')))
        (STAGE / 'source').mkdir(exist_ok=True)
        (STAGE / 'source' / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print('v21 protocol registered: 4 read-only schedules, 6 frozen models, 0 training', flush=True)


def verify():
    plan = prior.read(STAGE / 'plan.json')
    assert prior.sha(STAGE / 'plan.json') == prior.read(STAGE / 'plan_lock.json')['sha256']
    assert prior.sha(__file__) == plan['script_sha256']
    for name, digest in plan['dependencies'].items():
        assert prior.sha(ROOT / name) == digest, name
    import paired_lei_common_v16 as lock
    lock.verify()
    return plan


def context(method, seed):
    verify()
    ctx = prior.setup(method, seed)
    ctx['torch'].set_num_threads(1)
    for a in ctx['agents'].values():
        a.actor.eval()
        a.critic.eval()
    return ctx


def norm_equal(ctx, before):
    from main_followup_common_v15 import norm_equal as check
    check(before, ctx['sa'].state_norm_state_dict(), ctx['np'])


def capture(method):
    plan = verify()
    ctx = context(method, plan['capture_training_seed'])
    np, sa = ctx['np'], ctx['sa']
    sig = prior.signature(ctx['agents'])
    norms = copy.deepcopy(sa.state_norm_state_dict())
    original_norm = sa.RunningNorm.__call__
    raw_seen = {}

    def record_raw(self, x):
        out = original_norm(self, x)
        for name, obj in sa._NORMS.items():
            if obj is self:
                raw_seen[name] = (np.asarray(x, dtype=np.float32).copy(), out.copy())
                break
        return out

    sa.RunningNorm.__call__ = record_raw
    samples, counts, reservoirs, schedules = {}, {}, {}, []
    current = {'case_index': None}

    def observer(agent, state, feats, mask, result, env):
        role = agent.name
        if role not in ROLES:
            return
        ci = current['case_index']
        key = (ci, role)
        counts[key] += 1
        raw, reconstructed = raw_seen[role]
        np.testing.assert_array_equal(state, reconstructed)
        f = np.asarray(feats, dtype=np.float32)
        m = np.ones(len(f), dtype=np.float32) if mask is None else np.asarray(mask, dtype=np.float32)
        assert m[result[1]] > 0 and np.isfinite(raw).all() and np.isfinite(f).all()
        # Save the shared fields once; main's duplicated SCTM column is reconstructed later.
        shared = f if role == 'task' else f[:, :3]
        payload = dict(origin=method, source_training_seed=84, case_index=ci,
                       instance_seed=plan['instance_seed'], role=role, decision_ordinal=counts[key],
                       time=float(env.current_time), raw_state=raw.tolist(), features=shared.tolist(),
                       mask=m.tolist(), source_normalized_state=np.asarray(state).tolist(),
                       source_choice=int(result[1]))
        limit = plan['snapshots_per_role_case_origin']
        if len(samples[key]) < limit:
            samples[key].append(payload)
        else:
            replace = reservoirs[key].randrange(counts[key])
            if replace < limit:
                samples[key][replace] = payload

    ctx['install'](observer)
    for ci, case in enumerate(plan['cases']):
        current['case_index'] = ci
        for ri, role in enumerate(ROLES):
            key = (ci, role)
            samples[key], counts[key] = [], 0
            reservoirs[key] = random.Random(210000 + ci * 10 + ri)
        tick = time.time()
        result = ctx['one'](case, plan['instance_seed'])
        info = result[-1]
        assert info['done'] and abs(info['independent_ttc'] - result[0]) <= 1e-7
        schedules.append(dict(case_index=ci, case=case, ttc=result[0], decisions=result[1],
                              workload_fingerprint=info['workload_fingerprint'],
                              wall_seconds=time.time() - tick, done=True))
        write(STAGE / 'progress.json', dict(phase='capture', method=method, completed=ci + 1, total=2))
        print('capture', method, ci, 'done', round(time.time() - tick, 1), 'seconds', flush=True)
    rows = [r for key in sorted(samples) for r in sorted(samples[key], key=lambda x: x['decision_ordinal'])]
    for i, row in enumerate(rows):
        row['snapshot_id'] = f'{method}_{row["case_index"]}_{row["role"]}_{row["decision_ordinal"]}'
    assert len(rows) == 2 * 2 * plan['snapshots_per_role_case_origin']
    norm_equal(ctx, norms)
    assert prior.signature(ctx['agents']) == sig
    verify()
    write(STAGE / f'snapshots_{method}.json', dict(rows=rows, schedules=schedules,
          observed_decisions={f'{ci}/{role}': count for (ci, role), count in counts.items()},
          parameters_unchanged=True, normalizers_unchanged=True,
          new_training_episodes=0, optimizer_steps=0))


def candidate_tensors(ctx, role, rows):
    np, torch = ctx['np'], ctx['torch']
    f = np.asarray(rows['features'], dtype=np.float32)
    if role == 'machine' and ctx['adapter'] is None:
        f = np.concatenate([f, f[:, 2:3]], axis=1)
    return torch.as_tensor(f)[None], torch.as_tensor(rows['mask'], dtype=torch.float32)[None]


def scores_choice(ctx, agent, role, raw, f, m):
    if ctx['adapter']:
        scores = ctx['adapter'].logits(role, raw, f, m, agent.logit_scale)
        choice = scores.argmax(-1)
    else:
        scores = ctx['tm'].candidate_logits(role, raw, f, m, agent.logit_scale)
        choice = ctx['tm'].select_candidate_indices(role, raw, f, m, agent.logit_scale)
    return scores, choice


def predict(method):
    plan = verify()
    snapshots = [r for origin in plan['methods'] for r in prior.read(STAGE / f'snapshots_{origin}.json')['rows']]
    for seed in plan['seeds']:
        ctx = context(method, seed)
        np, torch = ctx['np'], ctx['torch']
        signature = prior.signature(ctx['agents'])
        norms = copy.deepcopy(ctx['sa'].state_norm_state_dict())
        g = torch.Generator().manual_seed(218000 + seed)
        eps = {role: torch.randn(plan['gaussian_samples_per_snapshot'], 5 if role == 'task' else 3, generator=g)
               for role in ROLES}
        rows = []
        with torch.no_grad():
            for snap in snapshots:
                role = snap['role']
                a = ctx['agents'][role]
                raw_state = np.asarray(snap['raw_state'], dtype=np.float32)
                state = ctx['sa'].get_norm(role, len(raw_state))(raw_state)
                if snap['origin'] == method and seed == 84:
                    np.testing.assert_array_equal(state, np.asarray(snap['source_normalized_state'], dtype=np.float32))
                x = torch.as_tensor(state)[None]
                raw, std = a.actor(x)
                f, m = candidate_tensors(ctx, role, snap)
                scores, choice_t = scores_choice(ctx, a, role, raw, f, m)
                choice = int(choice_t.item())
                if snap['origin'] == method and seed == 84:
                    assert choice == snap['source_choice'], snap['snapshot_id']
                valid = m[0] > 0
                n = int(valid.sum())
                assert valid[choice]
                # Row permutation is a physical-equivalence control, unlike feature interventions.
                order = torch.arange(f.shape[1] - 1, -1, -1)
                ps, pc = scores_choice(ctx, a, role, raw, f[:, order], m[:, order])
                perm_error = float((ps[:, order][:, valid] - scores[:, valid]).abs().max())
                assert perm_error <= 2e-5
                unique_top = int(((scores[0] == scores[0, valid].max()) & valid).sum()) == 1
                perm_phys = int(order[int(pc.item())])
                if unique_top:
                    assert perm_phys == choice
                if ctx['adapter']:
                    probs = scores.softmax(-1)[0]
                    distribution_kind = 'exact_categorical'
                else:
                    count = plan['gaussian_samples_per_snapshot']
                    sample_raw = raw + std * eps[role]
                    _, selected = scores_choice(ctx, a, role, sample_raw,
                                                f.expand(count, -1, -1), m.expand(count, -1))
                    probs = torch.bincount(selected, minlength=f.shape[1]).float() / count
                    distribution_kind = 'decoded_gaussian_MC256'
                p = probs[valid]
                entropy = float(-(p[p > 0] * p[p > 0].log()).sum())
                changed = []
                max_score_change = []
                field_names = (['BEWT', 'LWKR', 'CR', 'EDD', 'S/RT', 'SEAT'] if role == 'task'
                               else ['SURM', 'SDPT', 'SCTM'])
                for col in range(len(field_names)):
                    altered = f.clone()
                    ids = valid.nonzero().flatten()
                    if n > 1:
                        altered[0, ids, col] = torch.roll(f[0, ids, col], 1)
                        if role == 'machine' and ctx['adapter'] is None and col == 2:
                            altered[0, ids, 3] = altered[0, ids, 2]
                    new_scores, new_choice = scores_choice(ctx, a, role, raw, altered, m)
                    changed.append(bool(int(new_choice.item()) != choice))
                    max_score_change.append(float((new_scores[:, valid] - scores[:, valid]).abs().max()))
                rows.append(dict(snapshot_id=snap['snapshot_id'], origin=snap['origin'], case_index=snap['case_index'],
                                 role=role, valid_candidates=n, choice=choice,
                                 source_choice=snap['source_choice'], matches_source=choice == snap['source_choice'],
                                 raw_weights_or_query=raw[0].tolist(), score_vector=scores[0].tolist(),
                                 distribution_kind=distribution_kind, candidate_probability=probs.tolist(),
                                 deterministic_choice_probability=float(probs[choice]),
                                 normalized_candidate_entropy=entropy / math.log(n) if n > 1 else 0.,
                                 effective_candidate_count=math.exp(entropy),
                                 feature_column_names=field_names, feature_column_choice_changes=changed,
                                 feature_column_score_change=max_score_change,
                                 permutation_score_error=perm_error, permutation_physical_choice_changed=perm_phys != choice,
                                 permutation_original_unique_top=unique_top,
                                 normalizer_clip_fraction=float(np.mean(np.abs(state) >= ctx['sa']._NORMS[role].clip))))
        assert prior.signature(ctx['agents']) == signature
        norm_equal(ctx, norms)
        write(STAGE / 'predictions' / f'{method}_{seed}.json', dict(method=method, training_seed=seed, rows=rows,
              parameters_unchanged=True, normalizers_unchanged=True, optimizer_steps=0))
        print('paired input predictions', method, seed, len(rows), flush=True)
        del ctx
        gc.collect()
    verify()


def learning(method):
    plan = verify()
    result = []
    for seed in plan['seeds']:
        ctx = context(method, seed)
        torch, np, tm = ctx['torch'], ctx['np'], ctx['tm']
        signature = prior.signature(ctx['agents'])
        folder = (ROOT / 'experiments/fault_full_budget_20261105/training/A' / f'seed_{seed}' if method == 'A'
                  else ROOT / 'experiments/paired_lei_20261108/training' / f'seed_{seed}')
        latest = torch.load(folder / 'runtime_latest.pth', map_location='cpu', weights_only=False)
        previous = None
        for role in ROLES:
            saved, path = latest, folder / 'runtime_latest.pth'
            if not any(saved['buffers'][role]['policy_masks']):
                if previous is None:
                    previous = torch.load(folder / 'runtime_previous.pth', map_location='cpu', weights_only=False)
                saved, path = previous, folder / 'runtime_previous.pth'
            b = saved['buffers'][role]
            active = np.asarray(b['policy_masks']) > 0
            indices = np.where(active)[0]
            assert len(indices)
            if len(indices) > plan['cached_gradient_samples_per_role']:
                indices = indices[np.linspace(0, len(indices) - 1, plan['cached_gradient_samples_per_role']).astype(int)]
            actor = copy.deepcopy(ctx['agents'][role].actor)
            actor.load_state_dict(saved['agents'][role]['actor'])
            actor.eval()
            inputs = torch.as_tensor(np.asarray(b['states'])[indices], dtype=torch.float32)
            max_n = max(len(b['cands'][int(i)]) for i in indices)
            width = 6 if role == 'task' else (4 if method == 'A' else 3)
            ff = np.zeros((len(indices), max_n, width), dtype=np.float32)
            mm = np.zeros((len(indices), max_n), dtype=np.float32)
            for k, i in enumerate(indices):
                cf = np.asarray(b['cands'][int(i)])
                ff[k, :len(cf)] = cf
                mask = b['cand_masks'][int(i)]
                mm[k, :len(cf)] = 1. if mask is None else np.asarray(mask)
            feats = torch.tensor(ff, requires_grad=True)
            masks = torch.as_tensor(mm)
            old_lp = torch.as_tensor(np.asarray(b['log_probs'])[indices], dtype=torch.float32)
            mu, sigma = actor(inputs)
            if method == 'A':
                actions = torch.as_tensor(np.asarray(b['actions'])[indices], dtype=torch.float32)
                dist = torch.distributions.Normal(mu, sigma)
                lp = dist.log_prob(actions).sum(-1)
                entropy = dist.entropy().sum(-1).mean()
            else:
                logits = (actor.embed(feats) * mu.unsqueeze(1)).sum(-1) / math.sqrt(32)
                logits = logits.masked_fill(masks <= 0, tm.MASKNEG)
                dist = torch.distributions.Categorical(logits=logits)
                lp = dist.log_prob(torch.as_tensor(np.asarray(b['act_idx'])[indices], dtype=torch.long))
                entropy = dist.entropy().mean()
            error = float((lp.detach() - old_lp).abs().max())
            assert error <= 1e-4, (method, seed, role, error)
            adv, _ = tm.compute_gae(np.asarray(b['rewards']), np.asarray(b['values']), b['dones'],
                                    ctx['agents'][role].gamma, ctx['agents'][role].gae_lambda)
            all_adv = torch.as_tensor(adv, dtype=torch.float32)
            if method == 'A':
                all_adv = tm.standardize_advantages(all_adv, torch.as_tensor(active, dtype=torch.float32),
                    active_only=bool(role == 'machine' and ctx['config'].MACHINE_ACTIVE_ADV_NORM))
            elif len(all_adv) > 1:
                all_adv = (all_adv - all_adv.mean()) / (all_adv.std() + 1e-8)
            advantages = all_adv[indices]
            # First-order score-function signal at the stored behavior policy, no update.
            objective = -(lp * advantages).mean()
            named = list(actor.named_parameters())
            grads = torch.autograd.grad(objective, [feats] + [p for _, p in named],
                                        allow_unused=True, retain_graph=True)
            eg = (torch.autograd.grad(entropy, [p for _, p in named], allow_unused=True)
                  if entropy.requires_grad else [])
            norm = lambda gs: math.sqrt(sum(float(g.detach().double().square().sum()) for g in gs if g is not None))
            embed_grad = norm([g for (name, _), g in zip(named, grads[1:]) if name.startswith('embed.')])
            result.append(dict(method=method, training_seed=seed, role=role, cache_episode=saved['episode'],
                runtime_path=str(path), runtime_sha256=prior.sha(path), active_cache_population=int(active.sum()),
                gradient_batch_size=len(indices), maximum_behavior_logprob_error=error,
                actor_parameter_count=sum(p.numel() for _, p in named),
                candidate_feature_gradient_connected=grads[0] is not None,
                candidate_feature_gradient_norm=norm([grads[0]]), candidate_encoder_parameter_gradient_norm=embed_grad,
                actor_parameter_gradient_norm=norm(grads[1:]),
                policy_entropy_parameter_gradient_norm=norm(eg), entropy=float(entropy.detach()),
                optimizer_steps=0, live_model_parameters_unchanged=True,
                scope='cached behavior actor on copied tensors; score-function path only, not a full PPO minibatch/update audit'))
            assert (grads[0] is None) == (method == 'A')
            if method == 'Lei':
                assert embed_grad > 0
            del actor, feats, grads, eg
            gc.collect()
        assert signature == prior.signature(ctx['agents'])
        del latest, previous, ctx
        gc.collect()
        print('learning path', method, seed, 'checked without optimizer steps', flush=True)
    verify()
    write(STAGE / f'learning_{method}.json', dict(rows=result, optimizer_steps=0, parameters_unchanged=True))


def group_stats(rows):
    active = [r for r in rows if r['valid_candidates'] > 1]
    fields = rows[0]['feature_column_names']
    return dict(snapshots=len(rows), nonforced_snapshots=len(active),
                mean_normalized_candidate_entropy=stat.mean(r['normalized_candidate_entropy'] for r in active),
                mean_deterministic_choice_probability=stat.mean(r['deterministic_choice_probability'] for r in active),
                mean_effective_candidate_count=stat.mean(r['effective_candidate_count'] for r in active),
                mean_normalizer_clip_fraction=stat.mean(r['normalizer_clip_fraction'] for r in rows),
                feature_column_choice_change_rates={name: stat.mean(r['feature_column_choice_changes'][i] for r in active)
                                                   for i, name in enumerate(fields)},
                permutation_score_max_error=max(r['permutation_score_error'] for r in rows),
                permutation_unique_top_choice_violations=sum(r['permutation_original_unique_top'] and
                    r['permutation_physical_choice_changed'] for r in rows),
                permutation_tied_choice_changes=sum(not r['permutation_original_unique_top'] and
                    r['permutation_physical_choice_changed'] for r in rows))


def report():
    plan = verify()
    snapshots = {m: prior.read(STAGE / f'snapshots_{m}.json') for m in plan['methods']}
    for a, b in zip(snapshots['A']['schedules'], snapshots['Lei']['schedules']):
        assert a['case'] == b['case'] and a['workload_fingerprint'] == b['workload_fingerprint']
    predictions = {(m, seed): prior.read(STAGE / 'predictions' / f'{m}_{seed}.json')
                   for m in plan['methods'] for seed in plan['seeds']}
    expected_ids = [r['snapshot_id'] for m in plan['methods'] for r in snapshots[m]['rows']]
    for p in predictions.values():
        assert [r['snapshot_id'] for r in p['rows']] == expected_ids
        assert p['parameters_unchanged'] and p['normalizers_unchanged']
    summary = {}
    agreement = {}
    for method in plan['methods']:
        for role in ROLES:
            rs = [r for seed in plan['seeds'] for r in predictions[(method, seed)]['rows'] if r['role'] == role]
            summary[f'{method}/{role}'] = group_stats(rs)
            for origin in plan['methods']:
                summary[f'{method}/{role}/origin_{origin}'] = group_stats([r for r in rs if r['origin'] == origin])
    for role in ROLES:
        paired = [(a, b) for seed in plan['seeds']
                  for a, b in zip(predictions[('A', seed)]['rows'], predictions[('Lei', seed)]['rows'])
                  if a['role'] == role and a['valid_candidates'] > 1]
        agreement[role] = dict(n=len(paired), deterministic_choice_agreement=stat.mean(a['choice'] == b['choice'] for a, b in paired))
    learning_rows = [r for m in plan['methods'] for r in prior.read(STAGE / f'learning_{m}.json')['rows']]
    result = dict(status='complete', paired_snapshot_count=len(expected_ids), frozen_models=len(predictions),
                  schedules=4, summary=summary, same_state_method_agreement=agreement,
                  learning_path=learning_rows, new_training_episodes=0, optimizer_steps=0,
                  author_Lei_encoding_equivalence_confirmed=False, causal_TTC_attribution=False,
                  no_algorithm_changes=True, no_model_selection=True, caveats=plan['caveats'])
    write(STAGE / 'results.json', result)
    lines = ['# 候选信息与学习路径配对核查（v21）', '',
             '日期：2026-11-11。冻结参考主方法A与本地Lei各3个训练seed；全部原模型、基线、选模及历史结果保持不变。新增训练0回合，优化器更新0步。', '',
             '## 同一批物理状态怎样比较', '',
             '在seed84主方法和Lei各自的轻/重故障排程中保存原始未归一化状态及候选行；jnew=150，Ag=0.025/0.05，实例seed80000。共4次完整只读排程，每来源、每工况、每角色独立蓄水抽样120条，共960条快照。随后6个冻结模型全部读取这960条快照，分别应用自身归一化快照。来源模型seed84的输入和动作均精确重放。两个来源的轨迹不同，但对每一条快照双方读取完全相同的物理状态与候选信息。', '',
             '这不是新的TTC排名测试。只有两个seed84策略产生快照，其他seed在这些状态上属于离线诊断。机器状态以来源轨迹已选择的任务为条件，不代表双方完整联合策略会选择同一任务。', '',
             '## 输入及梯度路径', '',
             '|项目|参考主方法A|本地Lei|', '|---|---|---|',
             '|actor观测|任务27维、机器20维统计量|同样字段与维度，各用自身归一化器|',
             '|候选信息如何进入选择|规则优先级参与固定加权、归一化与调整解码|相同优先级进入可学习的32维非线性候选编码|',
             '|训练动作和log概率|采样5/3维高斯权重；PPO计算该权重的log概率|直接采样候选下标；PPO计算该候选的分类log概率|',
             '|候选是否直接进入actor策略损失|没有；候选通过执行结果和优势间接影响学习|有；梯度直接通过候选编码器|',
             '|AGV|学习规则权重并叠加SCTA|固定SCTA，无AGV actor更新|',
             '|critic|27维公开全局统计+噪声|31维+噪声，多4维暂存统计|',
             '|高层控制|没有暂存释放agent|额外store/release_all分类agent|', '',
             '主方法候选不直接进入高斯log概率，不等于没有学习或梯度错误：候选决定解码后的实际行动及回报，再经优势更新规则权重。Lei直接更新候选编码器，是结构差异。额外critic统计只用于价值估计；低层actor没有直接读取这4维，高层actor会读取。', '',
             '## 同状态下的候选选择与探索', '',
             '|方法/角色|非强制快照数（含3个模型）|归一化候选熵|确定性首选的概率|有效候选数 exp(H)|',
             '|---|---:|---:|---:|---:|']
    for method in plan['methods']:
        for role in ROLES:
            s = summary[f'{method}/{role}']
            lines.append(f'|{method}/{role}|{s["nonforced_snapshots"]}|{s["mean_normalized_candidate_entropy"]:.4f}|{s["mean_deterministic_choice_probability"]:.4f}|{s["mean_effective_candidate_count"]:.3f}|')
    lines += ['', '主方法分布由每状态256次σ=1高斯采样后经真实解码估计；Lei为精确分类概率。候选熵已除以log(有效候选数)，不能与原始高斯权重熵直接比较。低熵本身不证明训练不足或因果性，分类概率也不等价于重训后的探索质量。', '',
              '同一快照双方确定性选择一致率：' + '；'.join(f'{r} {agreement[r]["deterministic_choice_agreement"]:.2%}' for r in ROLES) + '。', '',
              '## 固定状态、单列候选信息干预', '',
              '对有效候选的一列优先级循环交换，保持其余输入、候选掩码和网络不变；机器SCTM的固定调整副本同步交换。下表为非强制状态上的确定性选择改变率。该人为干预可能破坏物理关联，只用于检查信息依赖，不能作为TTC改善或差距归因。', '',
              '|角色/特征|A选择改变率|Lei选择改变率|', '|---|---:|---:|']
    for role in ROLES:
        a = summary[f'A/{role}']['feature_column_choice_change_rates']
        b = summary[f'Lei/{role}']['feature_column_choice_change_rates']
        for name in a:
            lines.append(f'|{role}/{name}|{a[name]:.2%}|{b[name]:.2%}|')
    lines += ['', '## 训练缓存中的实际梯度', '',
              '每模型、每角色读取最新非空待更新缓存，必要时回退previous；复制缓存当时的actor并核对行为log概率。每组最多64个有效样本，仅计算一次原始score-function梯度；不调用optimizer.step。固定优势后的梯度范数受模型参数化影响，不能跨算法用大小判断学习好坏。', '',
              '|模型/角色|缓存回合|log概率最大误差|候选梯度连接|候选编码参数梯度范数|熵对actor参数梯度范数|',
              '|---|---:|---:|---|---:|---:|']
    for r in learning_rows:
        lines.append(f'|{r["method"]}{r["training_seed"]}/{r["role"]}|{r["cache_episode"]}|{r["maximum_behavior_logprob_error"]:.2g}|{r["candidate_feature_gradient_connected"]}|{r["candidate_encoder_parameter_gradient_norm"]:.4g}|{r["policy_entropy_parameter_gradient_norm"]:.4g}|')
    lines += ['', '## 结论边界与后续', '',
              '本轮能确认双方使用同源候选字段的方式和训练信号路径不同，不能仅凭这些差异证明哪一项导致27%–30%的TTC差距，也不能认定本地Lei违反原论文。作者E-6只公开端到端选择与层次释放结构，没有披露这套候选编码、完整critic和释放细则；作者实现是否采用相同领域输入仍待确认。', '',
              '所有候选干预都是只读诊断，没有推进反事实行动，没有弱化Lei，没有给主方法增加论文未公开的候选网络或模仿损失。本轮不自动启动重训。下一步应先查明直接候选编码和状态统计是否构成信息使用瓶颈；若新增训练对照，应作为有明确名字与固定预算的敏感性分支，保留原强基线，并以新的独立实例检验。', '',
              '逐快照预测、全部候选干预、每seed与每来源分组、参数/归一化校验见实验目录。未修改v14/v16/v19/v20的冻结实现与结果。']
    target = ROOT.parent / 'output/候选信息与学习路径配对核查-v21-2026-11-11.md'
    target.write_text('\n'.join(lines) + '\n', encoding='utf8')
    # Recheck all model bundles, rather than relying only on loaded tensor flags.
    import paired_lei_common_v16 as lock
    for model in plan['models'].values():
        lock.verify_bundle(model['model_path'])
        assert prior.sha(Path(model['model_path']) / 'checkpoint_manifest.json') == model['manifest_sha256']
    verify()
    write(STAGE / 'completion_audit.json', dict(status='passed', frozen_models=6,
          paired_snapshots=len(expected_ids), prediction_rows=sum(len(x['rows']) for x in predictions.values()),
          complete_shop_schedules=4, paired_workload_fingerprints=True, original_sources_verified=True,
          checkpoint_bundles_verified=True, all_parameters_and_normalizers_unchanged=True,
          new_training_episodes=0, optimizer_steps=0, report=str(target), report_sha256=prior.sha(target)))
    write(STAGE / 'progress.json', dict(status='complete', phase='complete', report=str(target)))
    print(json.dumps(dict(status='complete', agreement=agreement,
                          summaries={k: v for k, v in summary.items() if '/origin_' not in k}), ensure_ascii=True), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['init', 'capture', 'predict', 'learning', 'report'])
    parser.add_argument('--method', choices=['A', 'Lei'])
    args = parser.parse_args()
    if args.mode == 'init':
        init()
    elif args.mode == 'report':
        report()
    else:
        assert args.method
        {'capture': capture, 'predict': predict, 'learning': learning}[args.mode](args.method)
