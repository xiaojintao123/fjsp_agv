"""Task EATP/readiness and urgency use: frozen policies, read-only probes.

Realized readiness is a retrospective label; it never enters a policy.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import copy
import gc
import math
import random
import statistics as st
import time

import audit_candidate_learning_v21 as base

ROOT = base.ROOT
STAGE = ROOT / 'experiments/task_readiness_audit_20261111'


def init():
    old = base.verify()
    plan = dict(schema=1, purpose='task EATP readiness semantics and urgency after fixed SEAT adjustment',
                methods=['A', 'Lei'], seeds=[84, 85, 86], capture_seed=84, instance_seed=81000,
                cases=[dict(jnew=150, Ag=.025), dict(jnew=150, Ag=.05)], snapshots_per_case_origin=120,
                models=old['models'], new_schedules=4, new_training_episodes=0, optimizer_steps=0,
                source_snapshot_sampling='local reservoir RNG independent of all shop and actor RNGs',
                retrospective_labels='first completion of the predecessor operation in unchanged original trace; never fed to actor',
                probes_A=['baseline', 'no_SEAT_component', 'no_BEWT_component', 'uniform_weights',
                          'BEWT_heavy_weights', 'predecessor_prefix_SEAT', 'current_forecast_SEAT'],
                probes_Lei=['baseline', 'no_BEWT_component', 'predecessor_prefix_SEAT', 'current_forecast_SEAT'],
                use_for_model_selection=False, automatic_training=False,
                caveats=['one new instance seed; only seed84 policies generate physical trajectories',
                         'same-state input interventions do not measure causal TTC',
                         'SEAT replacement holds the original actor state fixed, deliberately isolating decoder/candidate effects',
                         'realized readiness depends on the subsequent original policy and future failures',
                         'passing the TS5 necessary bound does not guarantee positive-weight reachability'],
                script_sha256=base.prior.sha(__file__),
                dependency_sha256={name: base.prior.sha(ROOT/name) for name in
                                   ('audit_candidate_learning_v21.py', 'audit_rule_guidance_v19.py')},
                paper_sha256=base.prior.sha(Path('C:/Users/15971/Desktop/Li 等 - 2025 - Real-Time Scheduling for Flexible Job Shop With AGVs Using Multiagent Reinforcement Learning and Eff.pdf')))
    STAGE.mkdir(parents=True, exist_ok=True)
    if (STAGE/'plan.json').exists():
        assert base.prior.read(STAGE/'plan.json') == plan
    else:
        base.write(STAGE/'plan.json', plan)
        base.write(STAGE/'plan_lock.json', dict(sha256=base.prior.sha(STAGE/'plan.json')))
        (STAGE/'source').mkdir(exist_ok=True)
        (STAGE/'source'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print('v22 registered: 4 observation schedules; no training or action interventions', flush=True)


def verify():
    plan = base.prior.read(STAGE/'plan.json')
    assert base.prior.sha(STAGE/'plan.json') == base.prior.read(STAGE/'plan_lock.json')['sha256']
    assert base.prior.sha(__file__) == plan['script_sha256']
    for name, digest in plan['dependency_sha256'].items():
        assert base.prior.sha(ROOT/name) == digest
    base.verify()
    return plan


def norm_small(values, np, constant=None):
    x = np.asarray(values, dtype=np.float64)
    if float(x.max()-x.min()) < 1e-6:
        return np.full(len(x), 1/len(x) if constant is None else constant, dtype=np.float32)
    return ((x.max()-x)/(x.max()-x.min())).astype(np.float32)


def synthetic(ctx):
    # Actual source methods on a minimal, empty-resource shop; no rollout.
    env = ctx['tm'].ShopEnv.__new__(ctx['tm'].ShopEnv)
    env.cfg = ctx['config']
    env.current_time = 0.
    env.machines, env.agvs, env._attribute_cache = [], [], {}
    job = SimpleNamespace(job_id=999999, completed=False, current_op_idx=0, deliveries_completed=0,
                          operations=[dict(processing_time=10., machine_id=None)])
    task = dict(type='to_machine', op_idx=0)
    tlt = float(env.cfg.TLT_SEC)/60
    a = ctx['sa']._job_eatp(env, job, task)
    ready_a = env._task_ready(job, task)
    job.operations[0]['processing_time'] = 30.
    env._attribute_cache.clear()
    b = ctx['sa']._job_eatp(env, job, task)
    ready_b = env._task_ready(job, task)
    assert ready_a and ready_b and abs(a-(10+tlt)) < 1e-6 and abs(b-(30+tlt)) < 1e-6
    job.current_op_idx = 1
    job.deliveries_completed = 1
    env._attribute_cache.clear()
    final = dict(type='to_finished', op_idx=1)
    c = ctx['sa']._job_eatp(env, job, final)
    assert env._task_ready(job, final) and abs(c-tlt) < 1e-6
    return dict(first_task_ready=True, first_task_EATP_at_processing10=a,
                first_task_EATP_at_processing30=b, physical_readiness_unchanged=True,
                finished_processing_final_delivery_ready=True, final_delivery_EATP=c,
                result='literal EATP includes work after physical pickup; not equal to pickup wait',
                classification='semantic difference, not proof that the printed equation is implemented incorrectly')


def capture(method):
    plan = verify()
    ctx = base.context(method, 84)
    np, sa = ctx['np'], ctx['sa']
    before = base.prior.signature(ctx['agents'])
    norms = copy.deepcopy(sa.state_norm_state_dict())
    examples = synthetic(ctx)
    seen_raw = {}
    original_norm = sa.RunningNorm.__call__

    def norm_trace(self, x):
        out = original_norm(self, x)
        if self is sa._NORMS.get('task'):
            seen_raw['task'] = (np.asarray(x, dtype=np.float32).copy(), out.copy())
        return out
    sa.RunningNorm.__call__ = norm_trace
    state = dict(case_index=0, counts=0, samples=[], pending=None, hooks=False)
    completed = {}
    traces, schedules, observed_counts = [], [], []

    def install_events(env):
        machine_class = type(env.machines[0])
        original_finish = machine_class.finish_processing
        def observe_finish(self, now):
            job = self.current_job
            idx = job.current_op_idx if job else None
            out = original_finish(self, now)
            if job is not None:
                assert job.current_op_idx == idx+1
                completed[(job.job_id, idx+1)] = float(now)
            return out
        machine_class.finish_processing = observe_finish
        agv_class = type(env.agvs[0])
        original_add = agv_class.add_task
        def observe_add(self, task):
            pending = state['pending']
            if pending is not None:
                assert (task['job'].job_id, task['op_idx']) == (pending['job_id'], pending['op_idx'])
                if pending['snapshot'] is not None:
                    pending['snapshot']['_chosen_logistics'] = task
                state['pending'] = None
            return original_add(self, task)
        agv_class.add_task = observe_add
        state['hooks'] = True

    def observer(agent, observation, features, mask, result, env):
        if agent.name != 'task':
            return
        if not state['hooks']:
            install_events(env)
        assert state['pending'] is None
        state['counts'] += 1
        pick = len(state['samples'])
        if pick >= plan['snapshots_per_case_origin']:
            pick = state['rng'].randrange(state['counts'])
        chosen_task = env.task_pool[result[1]]
        pending = dict(job_id=chosen_task['job'].job_id, op_idx=int(chosen_task['op_idx']), snapshot=None)
        state['pending'] = pending
        if pick >= plan['snapshots_per_case_origin']:
            return
        raw, reproduced = seen_raw['task']
        np.testing.assert_array_equal(observation, reproduced)
        metas = []
        for tk in env.task_pool:
            job = tk['job']
            i = int(tk['op_idx'])
            n = len(job.operations)
            literal_stop = min(i+1, n+1)
            lp = env.remaining_processing(job, literal_stop)
            ld = env.remaining_delivery(job, literal_stop)
            pp = env.remaining_processing(job, i)
            pd = env.remaining_delivery(job, i)
            literal = sa._job_eatp(env, job, tk)
            assert abs(literal-lp-ld) < 1e-6
            ready = env._task_ready(job, tk)
            assert ready == bool(i == 0 or job.current_op_idx >= i)
            forecast = max(0., env._job_ready_time(job, tk)-env.current_time)
            assert math.isfinite(forecast)
            ewt = max(0., env.current_time+env.remaining_processing(job)+env.remaining_delivery(job)-job.due_date)*job.weight
            source = env._machine_by_loc(tk.get('from'))
            phase = ('ready' if ready else 'processing_predecessor' if source is not None and source.current_job is job
                     else 'queued_at_pickup_machine' if source is not None and job in source.input_buffer
                     else 'predecessor_transport_or_reservation')
            metas.append(dict(job_id=job.job_id, op_idx=i, n_operations=n, current_op_idx=job.current_op_idx,
                              type=tk['type'], physical_ready=bool(ready), readiness_phase=phase,
                              literal_EATP=literal, predecessor_prefix=pp+pd,
                              literal_processing=lp, literal_delivery=ld,
                              added_current_processing=lp-pp, added_current_delivery=ld-pd,
                              current_ready_forecast=forecast, raw_BEWT=ewt,
                              job_weight=job.weight, due_date=job.due_date,
                              source_machine_broken=bool(source is not None and source.is_broken(env.current_time))))
        f = np.asarray(features, dtype=np.float32)
        m = np.ones(len(f), dtype=np.float32) if mask is None else np.asarray(mask, dtype=np.float32)
        np.testing.assert_allclose(f[:, 5], norm_small([r['literal_EATP'] for r in metas], np), atol=2e-6, rtol=0)
        ewts = np.asarray([r['raw_BEWT'] for r in metas], dtype=np.float64)
        ewtn = (np.full(len(ewts), .5) if np.ptp(ewts) < 1e-6 else (ewts-ewts.min())/np.ptp(ewts))
        np.testing.assert_allclose(f[:, 0], ewtn, atol=2e-6, rtol=0)
        row = dict(snapshot_id=f'{method}_{state["case_index"]}_{state["counts"]}', origin=method,
                   case_index=state['case_index'], decision_ordinal=state['counts'], time=float(env.current_time),
                   raw_state=raw.tolist(), source_normalized_state=np.asarray(observation).tolist(),
                   features=f.tolist(), mask=m.tolist(), source_choice=int(result[1]), candidates=metas)
        pending['snapshot'] = row
        if len(state['samples']) < plan['snapshots_per_case_origin']:
            state['samples'].append(row)
        else:
            state['samples'][pick] = row

    ctx['install'](observer)
    for ci, case in enumerate(plan['cases']):
        state.update(case_index=ci, counts=0, samples=[], pending=None, rng=random.Random(228100+ci))
        completed.clear()
        tick = time.time()
        out = ctx['one'](case, plan['instance_seed'])
        assert out[-1]['done'] and state['pending'] is None
        for row in state['samples']:
            for candidate in row['candidates']:
                if candidate['physical_ready']:
                    candidate['realized_ready_delay'] = 0.
                else:
                    end = completed[(candidate['job_id'], candidate['op_idx'])]
                    assert end >= row['time']-1e-7
                    candidate['realized_ready_delay'] = max(0., end-row['time'])
            tk = row.pop('_chosen_logistics')
            pickup = float(tk.get('pickup_end', math.inf))
            delivery = float(tk.get('delivery_start', math.inf))
            observed = math.isfinite(pickup) and math.isfinite(delivery) and not tk.get('cancelled', False)
            row['chosen_actual_AGV_wait'] = max(0., delivery-pickup) if observed else None
            row['chosen_logistics_cancelled_or_unobserved'] = not observed
        traces.extend(sorted(state['samples'], key=lambda x: x['decision_ordinal']))
        schedules.append(dict(case_index=ci, case=case, done=True, ttc=out[0],
                              independent_ttc=out[-1]['independent_ttc'],
                              workload_fingerprint=out[-1]['workload_fingerprint'], wall_seconds=time.time()-tick))
        observed_counts.append(state['counts'])
        base.write(STAGE/'progress.json', dict(phase='capture', method=method, completed=ci+1, total=2))
        print('v22 capture', method, ci, 'seconds', round(time.time()-tick, 1), flush=True)
    base.norm_equal(ctx, norms)
    assert before == base.prior.signature(ctx['agents'])
    assert len(traces) == 2*plan['snapshots_per_case_origin']
    verify()
    base.write(STAGE/f'snapshots_{method}.json', dict(rows=traces, schedules=schedules,
               observed_counts=observed_counts, synthetic_examples=examples,
               parameters_unchanged=True, normalizers_unchanged=True,
               retrospective_readiness_not_used_by_policy=True, new_training_episodes=0, optimizer_steps=0))


def predict(method):
    plan = verify()
    snapshots = [r for origin in plan['methods'] for r in base.prior.read(STAGE/f'snapshots_{origin}.json')['rows']]
    for seed in plan['seeds']:
        ctx = base.context(method, seed)
        np, torch = ctx['np'], ctx['torch']
        sig = base.prior.signature(ctx['agents'])
        norms = copy.deepcopy(ctx['sa'].state_norm_state_dict())
        a = ctx['agents']['task']
        rows = []
        with torch.no_grad():
            for snap in snapshots:
                raw_state = np.asarray(snap['raw_state'], dtype=np.float32)
                obs = ctx['sa'].get_norm('task', len(raw_state))(raw_state)
                raw, _ = a.actor(torch.as_tensor(obs)[None])
                f = torch.as_tensor(snap['features'], dtype=torch.float32)[None]
                m = torch.as_tensor(snap['mask'], dtype=torch.float32)[None]
                valid = m[0] > 0
                n = int(valid.sum())
                probes = {}
                alterations = dict(baseline=(raw, f))
                without_ewt = f.clone(); without_ewt[:, :, 0] = 0.
                alterations['no_BEWT_component'] = (raw, without_ewt)
                for name, key in [('predecessor_prefix_SEAT', 'predecessor_prefix'),
                                  ('current_forecast_SEAT', 'current_ready_forecast')]:
                    ff = f.clone()
                    ff[0, :, 5] = torch.as_tensor(norm_small([r[key] for r in snap['candidates']], np))
                    alterations[name] = (raw, ff)
                if method == 'A':
                    no_seat = f.clone(); no_seat[:, :, 5] = 0.
                    heavy = torch.full_like(raw, -20.); heavy[:, 0] = 20.
                    alterations.update(no_SEAT_component=(raw, no_seat), uniform_weights=(torch.zeros_like(raw), f),
                                       BEWT_heavy_weights=(heavy, f))
                for name, (r, ff) in alterations.items():
                    scores, choice = base.scores_choice(ctx, a, 'task', r, ff, m)
                    selected = int(choice.item())
                    probes[name] = selected
                    assert bool(valid[selected])
                chosen = probes['baseline']
                if snap['origin'] == method and seed == 84:
                    np.testing.assert_array_equal(obs, np.asarray(snap['source_normalized_state'], dtype=np.float32))
                    assert chosen == snap['source_choice']
                s = f[0, :, 5]
                allowed = valid & ((5*(s[valid].max()-s)-1) <= 1e-5)
                raw_ewt = torch.as_tensor([r['raw_BEWT'] for r in snap['candidates']])
                urgent = valid & (raw_ewt >= raw_ewt[valid].max()-1e-6)
                urgency_distinct = bool(float(raw_ewt[valid].max()-raw_ewt[valid].min()) > 1e-6)
                ready = [i for i in range(len(snap['mask'])) if snap['mask'][i] > 0 and snap['candidates'][i]['physical_ready']]
                meta = snap['candidates'][chosen]
                rows.append(dict(snapshot_id=snap['snapshot_id'], origin=snap['origin'], case_index=snap['case_index'],
                                 method=method, training_seed=seed, valid_candidates=n, choice=chosen, probes=probes,
                                 raw_output=raw[0].tolist(), distinct_positive_urgency=urgency_distinct,
                                 global_most_urgent_all_outside_TS5=bool(urgency_distinct and not bool((urgent & allowed).any())),
                                 selected_global_most_urgent=bool(urgent[chosen]),
                                 normalized_BEWT_shortfall=float(f[0, valid, 0].max()-f[0, chosen, 0]),
                                 ready_candidate_exists=bool(ready), selected_unready_with_ready_alternative=bool(ready and not meta['physical_ready']),
                                 chosen_literal_EATP=meta['literal_EATP'], chosen_predecessor_prefix=meta['predecessor_prefix'],
                                 chosen_realized_ready_delay=meta['realized_ready_delay']))
        assert sig == base.prior.signature(ctx['agents'])
        base.norm_equal(ctx, norms)
        base.write(STAGE/'predictions'/f'{method}_{seed}.json', dict(rows=rows, parameters_unchanged=True,
                   normalizers_unchanged=True, optimizer_steps=0))
        del ctx
        gc.collect()
        print('v22 predict', method, seed, len(rows), flush=True)
    verify()


def mean(xs):
    return st.mean(xs) if xs else None


def pred_summary(rows):
    active = [r for r in rows if r['valid_candidates'] > 1]
    urgent = [r for r in active if r['distinct_positive_urgency']]
    ready = [r for r in active if r['ready_candidate_exists']]
    return dict(n=len(rows), nonforced_n=len(active), urgency_distinct_n=len(urgent),
                most_urgent_all_outside_TS5_rate=mean([r['global_most_urgent_all_outside_TS5'] for r in urgent]),
                selected_most_urgent_rate=mean([r['selected_global_most_urgent'] for r in urgent]),
                mean_normalized_BEWT_shortfall=mean([r['normalized_BEWT_shortfall'] for r in urgent]),
                selected_unready_with_ready_alternative_rate=mean([r['selected_unready_with_ready_alternative'] for r in ready]),
                probe_choice_change_rates={name: mean([r['probes'][name] != r['choice'] for r in active]) for name in active[0]['probes']})


def physical_summary(rows):
    cs = [c for r in rows for c, mask in zip(r['candidates'], r['mask']) if mask > 0]
    ready = [c for c in cs if c['physical_ready']]
    unready = [c for c in cs if not c['physical_ready']]
    selected = [r['candidates'][r['source_choice']] for r in rows]
    return dict(snapshots=len(rows), candidate_observations=len(cs), physically_ready_candidates=len(ready),
                ready_but_literal_positive_rate=mean([c['literal_EATP'] > 1e-6 for c in ready]),
                ready_literal_mean=mean([c['literal_EATP'] for c in ready]),
                ready_prefix_max=max([c['predecessor_prefix'] for c in ready], default=0.),
                unready_n=len(unready), unready_literal_MAE=mean([abs(c['literal_EATP']-c['realized_ready_delay']) for c in unready]),
                unready_prefix_MAE=mean([abs(c['predecessor_prefix']-c['realized_ready_delay']) for c in unready]),
                unready_current_forecast_MAE=mean([abs(c['current_ready_forecast']-c['realized_ready_delay']) for c in unready]),
                selected_unready_rate=mean([not c['physical_ready'] for c in selected]),
                chosen_AGV_wait_observed_n=sum(r['chosen_actual_AGV_wait'] is not None for r in rows),
                mean_observed_chosen_AGV_wait=mean([r['chosen_actual_AGV_wait'] for r in rows if r['chosen_actual_AGV_wait'] is not None]))


def report():
    plan = verify()
    snapshots = {m: base.prior.read(STAGE/f'snapshots_{m}.json') for m in plan['methods']}
    for a, b in zip(snapshots['A']['schedules'], snapshots['Lei']['schedules']):
        assert a['case'] == b['case'] and a['workload_fingerprint'] == b['workload_fingerprint']
        assert abs(a['ttc']-a['independent_ttc']) < 1e-7 and abs(b['ttc']-b['independent_ttc']) < 1e-7
    expected = [r['snapshot_id'] for m in plan['methods'] for r in snapshots[m]['rows']]
    predictions = {(m, seed): base.prior.read(STAGE/'predictions'/f'{m}_{seed}.json') for m in plan['methods'] for seed in plan['seeds']}
    for p in predictions.values():
        assert [r['snapshot_id'] for r in p['rows']] == expected
        assert p['parameters_unchanged'] and p['normalizers_unchanged']
    prediction_groups = {}
    for method in plan['methods']:
        rs = [r for seed in plan['seeds'] for r in predictions[(method, seed)]['rows']]
        prediction_groups[method] = pred_summary(rs)
        for seed in plan['seeds']:
            prediction_groups[f'{method}/seed_{seed}'] = pred_summary(predictions[(method, seed)]['rows'])
        for ci in (0, 1):
            prediction_groups[f'{method}/case_{ci}'] = pred_summary([r for r in rs if r['case_index'] == ci])
    physical = {}
    for method in plan['methods']:
        physical[method] = physical_summary(snapshots[method]['rows'])
        for ci in (0, 1):
            physical[f'{method}/case_{ci}'] = physical_summary([r for r in snapshots[method]['rows'] if r['case_index'] == ci])
    result = dict(status='complete', paired_snapshots=len(expected), prediction_rows=6*len(expected),
                  physical=physical, prediction=prediction_groups, retrospective_labels_not_policy_inputs=True,
                  confirmed_new_formula_violation=False, author_EATP_index_ambiguity_resolved=False,
                  causal_TTC_attribution=False, new_training_episodes=0, optimizer_steps=0,
                  no_algorithm_or_baseline_changed=True, caveats=plan['caveats'])
    base.write(STAGE/'results.json', result)
    lines = ['# 任务EATP就绪语义与拖期信息核查（v22）', '',
             '日期：2026-11-11。参考主方法A和本地Lei各3个冻结模型；用seed84两种策略分别在轻/重故障jnew=150、Ag=0.025/0.05、实例seed81000产生4条原排程，抽取480个任务状态。6个模型全部读取同一批原始状态与候选，各用自己的归一化快照。新增训练0回合、优化器更新0步、反事实排程0次。', '',
             '## 原文与物理就绪必须分开', '',
             '正文Table I将EATP称为工件最早可用时间；式(6)按一基Jth对配送与加工量累计到当前任务对应工序。本地literal_eq6沿用这一字面上界。因此EATP包含当前任务取料之后的配送与加工；它不是env._task_ready所表示的“工件现在能否从取料点拿走”，也不是实际等料时间。', '',
             '原文SEAT最小优先的文字与式(19)/(20)符号冲突、式(6)上界的语义歧义均为已登记问题。本轮没有把取料前缀或当前预测称为作者确认定义，没有按TTC排名换解释。来源：正文IV-A、Table I、式(6)、IV-D及补充材料B。', '',
             '真实源码的最小反例：首任务工件在原料区已可取料，待加工时间从10改为30分钟，EATP随之增加20分钟，物理就绪不变；全部加工已完成的成品运输仍有正EATP（最终配送量）。反例只作用于临时对象，没有修改任何模型、实例或生产轨迹。', '',
             '## 原轨迹上的就绪对照', '',
             '|来源轨迹|有效候选观察数|已就绪候选数|已就绪但EATP>0|这些候选平均EATP（分）|未就绪候选数|',
             '|---|---:|---:|---:|---:|---:|']
    for m in plan['methods']:
        r = physical[m]
        lines.append(f'|{m}|{r["candidate_observations"]}|{r["physically_ready_candidates"]}|{r["ready_but_literal_positive_rate"]:.2%}|{r["ready_literal_mean"]:.2f}|{r["unready_n"]}|')
    lines += ['', '候选观察会重复出现同一工件，不是独立实例数。实际就绪时间通过未干预轨迹中前序工序的完成事件回溯，含未来故障与后续派工的影响；该标签没有提供给网络。', '',
              '|来源轨迹|EATP对实际就绪等待的MAE|取料前缀MAE|当前就绪预测MAE|所选任务未就绪比例|所选任务实际AGV等料均值|',
              '|---|---:|---:|---:|---:|---:|']
    for m in plan['methods']:
        r = physical[m]
        lines.append(f'|{m}|{r["unready_literal_MAE"]:.2f}|{r["unready_prefix_MAE"]:.2f}|{r["unready_current_forecast_MAE"]:.2f}|{r["selected_unready_rate"]:.2%}|{r["mean_observed_chosen_AGV_wait"]:.2f}|')
    lines += ['', '前三列仅统计尚未就绪的候选，单位分钟。取料前缀只含前序服务量，未含队列与未来故障；当前预测也可能乐观。实际AGV等料均值只统计能观察到pickup_end和delivery_start且未取消的所选物流任务；AGV到达前的工件未就绪不等于AGV一定发生等待。误差小不能证明更符合作者方法，亦不能证明相应策略TTC更低。', '',
              '## 固定调整后拖期信息还能否改变选择', '',
              '|模型|非强制前向数|拖期信息有区分的状态数|最高BEWT候选全被TS=5必要边界排除|去掉BEWT列改变选择|去掉SEAT项改变选择|',
              '|---|---:|---:|---:|---:|---:|']
    for m in plan['methods']:
        r = prediction_groups[m]
        no_seat = r['probe_choice_change_rates'].get('no_SEAT_component')
        lines.append(f'|{m}|{r["nonforced_n"]}|{r["urgency_distinct_n"]}|{r["most_urgent_all_outside_TS5_rate"]:.2%}|{r["probe_choice_change_rates"]["no_BEWT_component"]:.2%}|{no_seat:.2%}|' if no_seat is not None else
                     f'|{m}|{r["nonforced_n"]}|{r["urgency_distinct_n"]}|{r["most_urgent_all_outside_TS5_rate"]:.2%}|{r["probe_choice_change_rates"]["no_BEWT_component"]:.2%}|不适用|')
    lines += ['', 'BEWT指预计加权拖期，数值大表示更紧迫。必要边界来自加权网络得分∈[0,1]、固定任务调整为5：SEAT比有效候选最大值低超过0.2时，不可能被主方法选中。该排除率是“所有最高BEWT候选都在带外”的比例；带内不保证正权重可达，更不代表最高BEWT就一定最优。Lei没有此固定约束，表中排除率仅表示共同候选在主方法约束下的性质。', '',
              '|模型|纯BEWT倾向权重改变选择|均匀规则权重改变选择|仅改为前序前缀SEAT改变选择|仅改为当前预测SEAT改变选择|有就绪替代却选择未就绪|',
              '|---|---:|---:|---:|---:|---:|']
    for m in plan['methods']:
        r = prediction_groups[m]
        q = r['probe_choice_change_rates']
        vals = [q.get('BEWT_heavy_weights'), q.get('uniform_weights'), q['predecessor_prefix_SEAT'],
                q['current_forecast_SEAT'], r['selected_unready_with_ready_alternative_rate']]
        lines.append('|'+m+'|'+'|'.join('不适用' if x is None else f'{x:.2%}' for x in vals)+'|')
    lines += ['', '全部是同状态只读前向，不执行这些替代动作。去BEWT只去掉候选评分中的该列，原actor观测保持不变；纯BEWT倾向用[20,-20,-20,-20,-20]原始权重近似该极端。前缀/当前预测替代只改候选SEAT列，不改actor原状态中的EATP统计，以隔离候选解码影响，不能冒充一致定义下的新方法评估。', '',
              '## 结论边界', '',
              '本轮可以区分字面EATP、物理就绪、服务量前缀和实际等待，量化固定SEAT是否盖过紧迫度；不能仅凭就绪误差或选择变化证明完整TTC差距的原因。没有发现新的明确公式实现冲突，作者EATP索引歧义仍未解决。因此没有修改已冻结的SEAT/EATP定义、没有启动重训、没有削弱Lei。', '',
              '逐候选当前属性、前序完成事件回溯标签、实际AGV等待、每seed/每故障级别前向结果保存在实验目录。已就绪、加工中、排队中、运输/预约中分别记录；实际等待标签始终不用于策略输入。']
    target = ROOT.parent/'output/任务EATP就绪语义与拖期信息核查-v22-2026-11-11.md'
    target.write_text('\n'.join(lines)+'\n', encoding='utf8')
    import paired_lei_common_v16 as lock
    for model in plan['models'].values():
        lock.verify_bundle(model['model_path'])
        assert base.prior.sha(Path(model['model_path'])/'checkpoint_manifest.json') == model['manifest_sha256']
    verify()
    base.write(STAGE/'completion_audit.json', dict(status='passed', schedules=4, snapshots=len(expected),
               paired_prediction_rows=6*len(expected), frozen_models=6, parameters_and_normalizers_unchanged=True,
               retrospective_labels_not_policy_inputs=True, protected_sources_and_models_verified=True,
               new_training_episodes=0, optimizer_steps=0, report=str(target), report_sha256=base.prior.sha(target)))
    base.write(STAGE/'progress.json', dict(status='complete', report=str(target)))
    print('v22 complete', prediction_groups, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['init', 'capture', 'predict', 'report'])
    p.add_argument('--method', choices=['A', 'Lei'])
    args = p.parse_args()
    if args.mode == 'init':
        init()
    elif args.mode == 'report':
        report()
    else:
        assert args.method
        {'capture': capture, 'predict': predict}[args.mode](args.method)
