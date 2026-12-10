"""Publish the independently reviewed decision, preserving original analysis."""
import shutil
import subprocess
import observable_baseline_v45 as c


def run():
    c.verify()
    s = c.read(c.STAGE / 'summary.json'); review = c.read(c.STAGE / 'independent_review.json')
    assert review['status'] == 'verified_complete' and review['summary_sha256'] == c.sha(c.STAGE / 'summary.json')
    selected = [r for r in s['comparisons'] if r['endpoint'] == 'selected']
    calibration = c.read(c.STAGE / 'exploratory_calibration.json')
    decision = dict(status='verified_complete', paired_short_training_admissible=s['paired_short_training_admissible'],
        paired_short_training_started=False, formal_models_replaced=False, PPO_optimizer_steps=0,
        auxiliary_heads=6, auxiliary_optimizer_steps=s['auxiliary_optimizer_steps'],
        frozen_collection_schedules=72, unique_train_instances=12, unique_validation_instances=6,
        unique_test_instances=6, heldout_source_policy_instance_pairs=18,
        roots=18, bridge_replays=18, fresh_continuations=s['fresh_continuations'],
        selected_comparisons=selected, all_endpoints=s['comparisons'],
        next_action='separately preregister paired short training' if s['paired_short_training_admissible'] else
            'no PPO pilot; first audit baseline errors at high-score variance-regression roots410/case5 and411/case2, then isolate scale-input extrapolation on train/validation and lock fresh tests',
        calibration_clue='leave410 log frozen behavior PopArt standardized input=-24.296, clipped at-10; other heldout policies within about1.15; association only,not verified cause or original model bug',
        limitations=['only6 unique new test instances,1 per case,shared across3 frozen source policies',
            '8 fixed future-policy streams per machine; exogenous fault worlds frozen at roots',
            'historical frozen native advantage affine,not a newly normalized/updated PPO batch',
            'score variance and supervised MSE are not TTC improvement or superiority to Lei'],
        plan_sha256=c.sha(c.STAGE / 'plan.json'), review_sha256=c.sha(c.STAGE / 'independent_review.json'))
    c.atomic(c.STAGE / 'completion_decision.json', decision)
    lines = ['# 可观测条件基线泛化验证 v45', '',
        '**结论：'+('通过离线预登记门槛，可另行登记单因素配对短训。' if s['paired_short_training_admissible'] else
        '同策略的新实例上能学习部分预测信号，但预测与梯度降噪的跨seed稳定性未通过门槛；不进入配对短训。')+'正式调度模型保持不变。**', '',
        '| 辅助头 | 口径 | MSE比 | 梯度方差比 | 预测门槛 | 方差门槛 |',
        '|---|---|---:|---:|---|---|']
    for r in s['comparisons']:
        label = '同策略、未见实例' if r['family'] == 'per_source' else '留一策略seed、未见实例'
        endpoint = '验证选模' if r['endpoint'] == 'selected' else '第30轮'
        lines.append(f"| {label} | {endpoint} | {r['predictive_equal_instance_MSE_ratio']:.4f} | {r['gradient_variance_ratio']:.4f} | {'通过' if r['predictive_gate'] else '未通过'} | {'通过' if r['variance_gate'] else '未通过'} |")
    lines += ['', '比值越低越好；1是冻结历史优势坐标下的原生零偏移。辅助头只读机器采样前缓存的观测，不读已选机器、当前AGV动作或未来轨迹结果。MSE按测试实例/策略组合等权；方差比为完整机器actor score向量trace方差之和的比。', '',
        '## 分seed结果', '', '| 口径 | 410 MSE比 | 411 MSE比 | 412 MSE比 | 410方差比 | 411方差比 | 412方差比 |', '|---|---:|---:|---:|---:|---:|---:|']
    for r in selected:
        pp, vv = r['predictive_seed_ratios'], r['variance_seed_ratios']
        lines.append('| '+r['family']+' | '+' | '.join(f'{d[str(seed)]:.4f}' for d in (pp, vv) for seed in c.SEEDS)+' |')
    lines += ['', '## 预算与公平性', '',
        f"完成72次冻结策略采集、6个辅助回归头、18个根状态、18次原后缀精确桥接及{s['fresh_continuations']}条全新续跑。只有辅助头进行了{s['auxiliary_optimizer_steps']}步Adam；调度actor、critic、原优化器更新为0。",
        '实际独立数据划分为12个训练实例、6个验证实例、6个测试实例，各由三个源策略采集。测试覆盖全部六种故障工况，每工况一个新实例；18表示策略×实例组合，不能当作18个独立物理实例。留一seed的训练/验证不含被测策略，所有测试实例也不出现在任何头的拟合、标准化或选模中。',
        '每头固定30个epoch，每5轮验证选模；第0轮常数和第30轮均保留。全部selected/final结果见原始summary.json。未根据测试排名更换结构、seed、预算或门槛。', '',
        '## 独立复核及数值恢复', '',
        '独立重算全部训练标准化、验证选模、测试预测、18根Gram矩阵方差与通过门槛；检查原模型/源文件哈希及共同时间段故障事件。一次float32 score消减误差触发技术停止，登记修正后只用双精度模型副本求诊断梯度，仍使用原float32行为概率及原一致性阈值。恢复前后输入、标签和轨迹索引逐位相同。汇总另发现均值梯度误差分母尺度不合适：保留最大旧误差约1.11e-5，核对有限精度恒等式delta_g=-c*sum(pi*score)，并按score尺度核对；最大修正相对误差约3.33e-6。未更改原始score、预测、轨迹或任何准入门槛。两次失败日志、原代码与修正均保留。', '',
        '## 后续定位线索（探索性）', '',
        '总体原生方差约77.5%来自seed412；只报总体下降会掩盖410/411的退化。同策略头在410/case5（200新工件、重故障）根状态的方差比约57.27，在411/case2（150新工件、轻故障）约14.14。其预测偏移分别约−1.221、0.571，而8流条件均值估计约−0.114、−0.003。有限MC下这些值仍有不确定性，但已明确提示优先审计这些高score状态的偏移预测和校准，不能只修跨seed输入尺度。',
        '留出410时，log PopArt输入离开训练支持范围：约−24.3个训练标准差，被既定规则裁剪至−10；留出411/412约为1.15/0.83。它与410的泛化退化同时出现，尚不能证明因果，不能直接据此改正式模型。建议先在辅助头范围单独验证尺度输入与策略条件校准，再锁定新的独立测试；当前测试已暴露，后续调参不能继续把它称为未见确认集。',
        '监督误差分解只作诊断，没有用测试标签校准预测、重拟合辅助头或改变准入结果。', '',
        '## 解释边界', '',
        '方差估计每动作只有8条未来策略流，外生故障世界在根上冻结。主分析报告病例bootstrap；独立复核另给三个策略共享同一物理实例的联合病例bootstrap敏感性。这些不是可靠的训练seed总体置信保证。',
        '本轮沿用历史MUC的固定仿射坐标；真实PPO若未来集成，仍须验证行为时缓存原始基线与更新时PopArt/active优势标准化的映射、多epoch裁剪及学习非平稳性。',
        '没有调度训练收益或TTC改善证据，也没有新的Lei优劣结论。正式模型、论文公开参数和Lei实现均未改动。', '',
        '完整记录：'+str(c.STAGE)]
    text = '\n'.join(lines) + '\n'
    archive = c.STAGE / 'analysis_report_original.md'
    if not archive.exists(): shutil.copy2(c.REPORT, archive)
    c.REPORT.write_text(text, encoding='utf8')
    (c.STAGE / 'completion_report.md').write_text(text, encoding='utf8')
    (c.STAGE / 'research/completion_review.md').write_text(text, encoding='utf8')
    supplemental = c.STAGE / 'supplementary_source'; supplemental.mkdir(exist_ok=True)
    for name in ('review_baseline_v45.py', 'inspect_calibration_v45.py', 'finish_baseline_v45.py'):
        shutil.copy2(c.ROOT / name, supplemental / name)
    files = {str(p.relative_to(c.STAGE)): c.sha(p) for p in c.STAGE.rglob('*')
        if p.is_file() and '.git' not in p.parts and p.name != 'completion_manifest.json'
        and not p.name.endswith(('.out', '.err', '.tmp')) and p.name != 'queue.json' and 'progress' not in p.parts}
    c.atomic(c.STAGE / 'completion_manifest.json', dict(files=files, report_sha256=c.sha(c.REPORT)))
    subprocess.run(['git', '-C', str(c.STAGE), 'add', 'summary.json', 'root_variance_results.json', 'predictive_results.json',
        'head_selection_lock.json', 'prediction_lock.json', 'independent_review.json', 'result_manifest.json',
        'completion_manifest.json', 'completion_decision.json', 'completion_report.md', 'analysis_report_original.md',
        'exploratory_calibration.json', 'supplementary_source', 'research/completion_review.md',
        'research/findings.md', 'research/research-state.yaml', 'research/research-log.md'], check=True)
    subprocess.run(['git', '-C', str(c.STAGE), '-c', 'user.name=Codex', '-c', 'user.email=codex@local',
        'commit', '-qm', 'research(results): retain offline generalization and short-training admission decision'], check=True)
    c.atomic(c.STAGE / 'queue.json', dict(status='complete', phase='independently_verified_complete',
        frozen_schedules_complete=72, fresh_continuations_complete=s['fresh_continuations'],
        paired_short_training_admissible=s['paired_short_training_admissible'],
        PPO_optimizer_steps=0, report=str(c.REPORT), recovery='analysis-only numerical checks; no physical data or heads rerun'))
    print(c.REPORT, flush=True)


if __name__ == '__main__': run()
