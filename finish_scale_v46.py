"""Concise final evidence packet, without changing any experimental result."""
import shutil
import subprocess
import scale_baseline_v46 as c

REPORT=c.ROOT.parent/'output/基线偏差与尺度输入核对结论-v46-2026-11-21.md'


def run():
    c.verify();s=c.read(c.STAGE/'summary.json');assert s['status']=='independently_verified_complete'
    assert s['PPO_optimizer_steps']==0 and not s['short_training_started'] and not s['formal_models_replaced']
    manifest=c.read(c.STAGE/'result_manifest.json')
    for name,h in manifest['files'].items():assert c.sha(c.STAGE/name)==h,name
    assert c.sha(c.REPORT)==manifest['report_sha256']
    audit_dir=c.ROOT/'experiments/baseline_bias_audit_20261121';audit=c.read(audit_dir/'audit.json')
    selected=[r for r in s['comparisons'] if r['endpoint']=='selected']
    conclusions=dict(status='verified_complete',PPO_optimizer_steps=0,formal_models_replaced=False,
        main_training_started=False,candidate_admission=s['candidate_admission'],
        retrospective_bias_finding='at two requested roots, prediction error dominates ordinary-vs-score-optimal target mismatch; high score magnifies incorrect scalar offsets',
        numerical_finding='original float32 auxiliary log-scale column has nonzero fitted std despite one unique value; last-column-only float64 and masking positive controls agree',
        prospective=s['comparisons'],effects=s['effects'],
        new_frozen_schedules=s['new_frozen_schedules'],unique_new_instances=s['unique_new_test_instances'],
        fresh_continuations=s['fresh_continuations'],auxiliary_optimizer_steps=s['auxiliary_optimizer_steps'],
        no_TTC_gain_or_Lei_superiority_established=True,
        next_direction='keep main policies frozen; distinguish predictable calibration error from hidden future-fault world variability at high-score states before any auxiliary loss change',
        summary_sha256=c.sha(c.STAGE/'summary.json'),audit_sha256=c.sha(audit_dir/'audit.json'))
    c.atomic(c.STAGE/'completion_review.json',conclusions)
    admitted=[k for k,v in s['candidate_admission'].items() if v]
    headline=('候选'+', '.join(admitted)+'通过本次离线绝对门槛；本轮仍不启动主模型训练。' if admitted else
        '尺度输入相关修正仍未通过全部离线门槛，不进入主模型配对短训。')
    lines=['# 基线偏差与尺度输入核对结论 v46','','**'+headline+'**','',
        '已按顺序完成旧退化状态的偏差审计、尺度统计/输入三组配对辅助头及新实例确认。主调度模型、原critic与优化器、状态、奖励、MS和sigma均未改动。','',
        '## 先核对退化原因','',
        '| 旧状态（同策略头） | 原预测偏移 | 续跑普通均值±MCSE | score最优偏移 | 梯度方差比 |',
        '|---|---:|---:|---:|---:|']
    for r in audit['rows']:
        if r['family']=='per_source' and (r['seed'],r['case_index']) in ((410,5),(411,2)):
            lines.append(f"| {r['seed']} / case{r['case_index']} | {r['predicted_offset']:.4f} | {r['ordinary_MC_offset']:.4f}±{r['ordinary_MC_SE']:.4f} | {r['score_optimal_MC_offset']:.4f} | {r['variance_ratio']:.2f} |")
    lines+=['','在当前冻结故障世界的估计下，这两处普通条件均值与score最优值非常接近，局部额外方差主要来自预测偏移与该世界最优偏移的差距。完整梯度方差的二次式核对表明，偏移差距被较大的score放大。此结论针对已暴露的两个状态和既有8流估计，不能外推为全部训练状态的唯一原因。',
        '未来故障日历对辅助头不可见，而上述oracle续跑固定了这个隐藏世界。因此该偏移差距仍混有未观测未来扰动，尚未分开可学习的校准偏差与不可观测世界随机性；不能把全部差距认定为网络拟合错误，更不能把未来日历加进输入来追平oracle。','',
        '还确认辅助回归头的常数log PopArt列存在float32统计误差：真实标准差为0，原拟合统计约0.000796（410）及0.001246（411），使无信息常数被映为约−1。此问题属于辅助头输入预处理，尚未接入正式调度模型，因此没有新的主模型TTC结论。','',
        '## 再单独比较尺度影响','',
        'full_replay精确重放原辅助头；scale_precise只将最后尺度列的均值/标准差统计改为float64；scale_zero只将该归一化坐标置0。其他输入、标签、网络、初始化、样本顺序、30轮预算和验证选模规则保持一致。',
        '六个原实现头的七个检查点模型张量与曲线逐位一致；同策略中尺度为常数，精确统计组与屏蔽组的三个头模型张量逐位一致。通过这两个控制，区分数值表示变化与跨策略尺度特征作用。','',
        '| 组别 | 头家族 | 新实例MSE/原生 | 梯度方差/原生 | 预测门槛 | 方差门槛 |',
        '|---|---|---:|---:|---|---|']
    for r in selected:lines.append(f"| {r['arm']} | {r['family']} | {r['MSE_ratio']:.4f} | {r['variance_ratio']:.4f} | {'通过' if r['predictive_gate'] else '未通过'} | {'通过' if r['variance_gate'] else '未通过'} |")
    lines+=['','比值小于1更好。MSE按实例/源策略组合等权，方差按根状态trace方差之和计算；两者不是同一指标。完整分seed、工况、第30轮及两个预登记相对对照均保留。',
        '绝对MSE指标为各实例MSE/原生MSE比值的平均；相对对照为各实例候选MSE/对照MSE比值的平均。参照不同，两个绝对均值的商不等于相对表中的均值。','',
        '| 组别/家族 | 410方差比 | 411方差比 | 412方差比 |','|---|---:|---:|---:|']
    for r in selected:
        v=r['variance_seed_ratios'];lines.append('| '+r['arm']+'/'+r['family']+' | '+' | '.join(f'{v[str(seed)]:.4f}' for seed in c.SEEDS)+' |')
    lines+=['','## 决定与证据边界','',
        headline,
        '本轮完成18个辅助头、'+str(s['auxiliary_optimizer_steps'])+'步辅助Adam、36次冻结策略排程、12个全新物理测试实例（六工况各2个）、18次原RNG桥接及'+str(s['fresh_continuations'])+'条全新续跑。新增主模型PPO更新为0。',
        '新测试在全部18头选模并锁定后才采集；18根预测先于新续跑锁定。旧测试仅用于回顾性诊断，未用于本次新测试拟合或选模。新根方差覆盖6个物理实例×3个策略，不可当作18个独立物理实例。每动作8流、外生故障根世界固定，统计精度有限。',
        '数值正确的输入处理不自动保证更低预测误差、梯度方差或更好TTC。下一步应先区分高score状态中可学习的校准误差与隐藏未来扰动，再决定辅助头目标或覆盖是否需要改动，而不直接增加主模型回合。任何下一项改动仍需单独登记新验证，当前新测试此后应视为已暴露。','',
        '[完整三组对照与末轮结果]('+c.REPORT.as_posix()+')',
        '[旧状态偏差审计]('+(c.ROOT.parent/'output/条件基线退化状态偏差审计-v46-2026-11-21.md').as_posix()+')']
    text='\n'.join(lines)+'\n';REPORT.write_text(text,encoding='utf8')
    (c.STAGE/'research/completion_review.md').write_text(text,encoding='utf8')
    source=c.STAGE/'supplementary_source';source.mkdir(exist_ok=True);shutil.copy2(__file__,source/'finish_scale_v46.py')
    files={str(p.relative_to(c.STAGE)):c.sha(p) for p in c.STAGE.rglob('*') if p.is_file() and '.git' not in p.parts and p.name not in ('queue.json','completion_manifest.json') and not p.name.endswith(('.out','.err','.tmp')) and 'progress' not in p.parts}
    c.atomic(c.STAGE/'completion_manifest.json',dict(files=files,report_sha256=c.sha(REPORT)))
    subprocess.run(['git','-C',str(c.STAGE),'add','completion_review.json','completion_manifest.json','research/completion_review.md','supplementary_source'],check=True)
    subprocess.run(['git','-C',str(c.STAGE),'-c','user.name=Codex','-c','user.email=codex@local','commit','-qm','research(review): conclude bias and scale checks without PPO training'],check=True)
    print(REPORT,flush=True)


if __name__=='__main__':run()
