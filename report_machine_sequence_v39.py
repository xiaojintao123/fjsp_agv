"""Dated synthesis after all v39 outcomes; no training or model modification."""
import json
import shutil
from pathlib import Path
import machine_sequence_v39 as c


def main():
    c.verify();stage=c.STAGE;s=c.read(stage/'summary.json');review=c.read(stage/'completion_review.json')
    assert review['status']=='verified_complete'
    for seed in (310,312):
        progress=c.read(stage/'progress'/f'seed_{seed}.json')
        assert progress['status']=='complete' and progress['completed']==progress['total']==24
        assert progress['parameters_optimizers_RMS_unchanged']
    result={seed:s['by_seed'][str(seed)] for seed in (310,312)}
    queue_share=100*result[310]['mean_phase_TTC_delta']['machine_queue']/(result[310]['alternative_mean_TTC']-result[310]['baseline_mean_TTC'])
    decision=dict(client_date='2026-11-20',status='no_training_change_promoted',training_started=False,
        supported_mechanism='source-specific tradeoff between operation processing speed and estimated machine completion/queue load, with subsequent multiagent response',
        retained=['machine residual','MS=1','public state and reward definitions','all models, seeds, and unfavorable outcomes'],
        avoid=['universal takeover by original actor','uniformly increasing SCTM preference','removing machine residual','clipping negative rule weights merely because negative','adding episodes without a learning hypothesis'],
        next_single_factor='replay actual machine PPO updates stratified by SDPT/SCTM conflict and2/2,3/3 candidate structure; hold inputs/RMS/residual/task/AGV fixed while measuring whether rule updates follow sampled advantages and change executed ordering',
        candidate_training_hypothesis='target the machine rule learning channel and joint rule/residual credit, rather than a universal increase in SCTM or copying the original reference; exact loss/sampling definition is not selected by this frozen trace study',
        entry='after selecting a concrete update change and passing probability/gradient/execution checks, preregister equal-budget paired300-episode training with three fresh training seeds; evaluate TTC and all adverse results; a learning-only change is not required to improve TTC before any weights are updated',
        limitations=['no newly confirmed code conflict','no validated TTC-improving training repair','exposed diagnostic instances only','the attention candidate is an algorithm modification, not the formal paper replica','no proof of superiority over Lei'])
    c.atomic(stage/'training_decision.json',decision)
    labels={'processing':'加工阶段','machine_queue':'机器缓冲排队','repair_at_buffer':'缓冲区维修等待',
        'loaded_transport':'载货运输','pickup':'取货行程','all_type_machines_broken':'该类型机器全故障','AGV_or_release_wait':'等待派车/任务释放等'}
    lines=['# 连续选机的seed310/312差异诊断（v39，2026-11-20）','',
        '完成来源310与312各12个锁定状态的原策略/持续原版机器规则接管，共48条续跑。所有轨迹精确复现v38；0新增训练回合、0优化器更新，正式模型未替换。', '',
        '**本轮证据指向两来源对加工速度（SDPT）与机器完工/排队负荷（SCTM）的不同权衡。原版接管在310上更多转向加工快的机器，在312上更多转向SCTM较优但加工较慢的机器。不能把原版机器策略当作对全部seed都更优的训练目标。**', '',
        '## 总体结果与实际加工工作量', '',
        '| 指标（每条锚点排程平均） | 来源310 | 来源312 |','|---|---:|---:|']
    values=[('原策略平均TTC','baseline_mean_TTC'),('持续接管平均TTC','alternative_mean_TTC'),('TTC变化（均值之比，%）','ratio_of_mean_TTC_change_pct'),
        ('TTC改善状态数/12','TTC_wins'),('TTC与完整奖励同时改善/12','joint_wins'),('实际接管的非强制选机次数','mean_used_nonforced'),
        ('实际改变机器次数','mean_changed_machines'),('最终成功加工总时长变化（min，探索性）','exploratory_mean_successful_processing_delta'),
        ('重复/损失加工时长变化（min，探索性）','exploratory_mean_repeated_processing_delta')]
    for name,key in values:
        if key in ('TTC_wins','joint_wins'):lines.append(f'|{name}|{result[310][key]}|{result[312][key]}|')
        else:lines.append(f'|{name}|{result[310][key]:.3f}|{result[312][key]:.3f}|')
    lines+=['',
        '“最终成功加工总时长”按每道工序最终使用机器的加工时间求和；分支共享开始前的工序前缀。再用物理加工时间减去成功加工工作量，并将当前工序在开始时已经加工的时长加回，核对重复/损失加工。该扩展记账在全部轨迹完成后追加，属于探索性分析，未选择有利子集。', '',
        '310平均物理加工时间减少498.70 min，其中成功加工工作量减少478.25 min，约占95.90%；312平均物理加工时间增加285.60 min，其中成功加工工作量增加272.75 min，约占95.50%。这说明观察到的加工时间差主要对应机器速度选择，重复加工只占较小部分；不能把差异主要归于故障样本或维修次数。', '',
        '## 拖期累计在哪里', '',
        '对每个未完成且已过交期的工件，在每个事件间隔累计weight×dt，并按互斥物理状态记账。下面是接管减原策略的平均变化；各行加总精确等于最终TTC变化。它解释拖期在哪种状态累积，并不把各阶段当作隔离的因果贡献。', '',
        '| 拖期积分阶段 | 来源310 | 来源312 |','|---|---:|---:|']
    for key in c.PHASES:
        lines.append(f'|{labels[key]}|{result[310]["mean_phase_TTC_delta"][key]:+.3f}|{result[312]["mean_phase_TTC_delta"][key]:+.3f}|')
    lines += [f'|合计|{result[310]["alternative_mean_TTC"]-result[310]["baseline_mean_TTC"]:+.3f}|{result[312]["alternative_mean_TTC"]-result[312]["baseline_mean_TTC"]:+.3f}|','',
        f'310净TTC下降中约{queue_share:.2f}%记在机器排队阶段，另外加工阶段拖期也下降。312机器排队阶段仅减少74.84，而加工阶段增加242.21，最终TTC增加165.35。维修会改变后续队列与派车，相关影响可能出现在其他阶段，不能由“直接维修等待积分较小”推断故障无影响。', '',
        '## 同一观测下规则与残差怎样选择', '',
        '以下只使用H0原策略自身轨迹的非强制选机状态，对双方在同一候选特征、可行集合下作影子比较；没有把两个来源的不同状态当成相同输入。所有PDR特征都以数值较大为较优，原版机器actor使用其自身保存RMS。', '',
        '| 原策略轨迹上的同状态比较 | 来源310 | 来源312 |','|---|---:|---:|']
    pb={seed:s['probes'][f'{seed}/0'] for seed in (310,312)}
    metrics=[('非强制状态数','nonforced',False),('完整候选策略与原版选择不同','full_disagrees_original_rate',True),
        ('仅规则与原版选择不同','rule_disagrees_original_rate',True),('残差将仅规则拉回原版选择','residual_toward_original_rate',True),
        ('残差将仅规则拉离原版选择','residual_away_original_rate',True),('仅换原版actor的RMS会改变原版选择','original_RMS_swap_changes_choice_rate',True),
        ('仅换候选actor的RMS会改变候选选择','attention_RMS_swap_changes_choice_rate',True)]
    for label,key,pct in metrics:
        a,b=pb[310][key],pb[312][key]
        lines.append(f'|{label}|{100*a:.2f}%|{100*b:.2f}%|' if pct else f'|{label}|{a}|{b}|')
    lines+=['',
        '| 双方实际分歧状态，原版减完整候选的平均特征差 | 来源310 | 来源312 |','|---|---:|---:|']
    for i,name in enumerate(('SURM（低利用率偏好）','SDPT（短加工时间偏好）','SCTM（小机器完工时间偏好）')):
        lines.append(f'|{name}|{pb[310]["changed_original_minus_full_features"][i]:+.3f}|{pb[312]["changed_original_minus_full_features"][i]:+.3f}|')
    lines += ['',
        '310的原版选择相对当前候选提高SDPT特征约0.469、降低SCTM约0.360；312则降低SDPT约0.449、提高SCTM约0.536。这与实际加工工作量一降一升相符。不能统一加强SCTM调整来处理两组差距。', '',
        '残差在两组都更多把规则排序拉向原版，既有残差不能直接删除。原版actor切换双方机器RMS只改变约0.26%/0.60%的选择，远小于完整策略分歧率；因此本轮差异不能仅归为原版RMS。候选actor对RMS仍有8.90%–10.58%的选择敏感性，不能据影子探针断言RMS对TTC无影响。', '',
        '原策略轨迹2/2候选结构的完整选择分歧率：310为22.84%，312为2.32%；3/3结构两组都约22%。这为下一步审计规则学习通道提供了具体状态分组，不等于已经验证梯度修复能改善TTC。', '',
        '## 未来任务与AGV的响应', '',
        '全部24对轨迹的首次分歧都发生在同一时刻、同一任务/工序、同一AGV，仅机器不同。之后按共同job/op的首次指派匹配，约88.13%（310）和85.70%（312）的AGV编号发生变化；任务首次指派序列相关性仍约0.986/0.989。机器替换会改变未来环境和派车选择，不能把本轮收益解释为整个后续轨迹都固定任务和AGV。', '',
        '## 样本暴露与局限', '',
        '310状态后的剩余决策约占完整排程59.50%，312约45.02%；平均接管次数也不同。因此两来源并非从相同状态或相同干预长度开始。使用旧v34的整条排程机器策略包替换作为已暴露参考，310为-29.37%，312为-1.83%：312尾段接管的+0.45%不能推广成原版机器包在其整条排程都更差。旧数据只作解释，没有新选模或新增独立测试。', '',
        '| 来源/诊断实例 | 平均TTC变化 | 改善状态数 |','|---|---:|---:|']
    for key,g in s['by_seed_instance'].items():lines.append(f'|{key}|{g["ratio_of_mean_TTC_change_pct"]:+.3f}%|{g["TTC_wins"]}/6|')
    lines += ['',
        '## 训练决策', '',
        '保留机器残差、MS=1以及现有公开状态/奖励定义。本轮未确认新的模型代码错误，负规则权重本身也不构成实现冲突。重点从统一接管/增加回合转为机器规则分支能否学习加工速度与排队负荷的权衡。', '',
        '下一项应回放机器头真实PPO更新，分别检查SDPT/SCTM冲突状态、2/2与3/3结构：固定输入归一化、残差和其他角色，核对采样优势、规则更新方向与实际执行排序是否一致，再确定具体损失或学习通道改动。尚不能根据负权重、梯度幅度或“更像原版”直接选定训练修复。', '',
        '确定具体单项改动并通过概率、梯度和执行一致性检查后，可登记三个新训练seed、每臂300回合的等预算配对短训，以TTC和全部失败结果检验；不能要求仅改变学习方式却尚未更新权重时先有TTC收益。本轮不启动重训；没有得到已超过Lei或已复现论文整体领先的结论。', '',
        '## 全部24个状态', '',
        '| 来源 | 工况序号 | 实例 | 起始候选层 | TTC变化 | 成功加工工作量变化/min | 排队阶段TTC变化 | 首次分歧相对决策序号 |',
        '|---|---:|---:|---|---:|---:|---:|---:|']
    for r in s['pairs']:
        lines.append(f'|{r["source"]}|{r["case_index"]}|{r["instance"]}|{r["stratum"]}|{r["TTC_change_pct"]:+.3f}%|{r["processing_work"]["successful_processing_delta"]:+.1f}|{r["phase_TTC_delta"]["machine_queue"]:+.2f}|{r["first_divergence"]["index"]}|')
    lines += ['',
        '工况序号0..5依次为(Jnew,Ag)=(100,.025),(100,.05),(150,.025),(150,.05),(200,.025),(200,.05)。序号从0开始。全部状态、负结果及每job的拖期差均保留。', '',
        '## 验证与证据', '',
        f'48条轨迹的动作、奖励、机器value和终态在运行时逐条与v38精确比较；影子排序与实际接管选择一致。事件积分的拖期、机器空闲和AGV等待核对通过；等待核对含起始未结算等待及故障取消任务等待。逐工件TTC与阶段差分恒等式通过，最大总记账误差{review["maximum_accounting_error"]:.3g}。加工工作量与物理加工时长差分核对通过。两个来源均有完整参数/优化器/RMS冻结记录，原v38源码、协议和结果保持原hash。', '',
        '结果目录：`fjsp_agv/experiments/machine_sequence_diagnosis_20261120/`。完整数值为`summary.json`，复核为`completion_review.json`，训练决定为`training_decision.json`，逐决策轨迹为`results/seed_*/c*_i*/h*.json.gz`。所有结果属于既有实例上的机制诊断。']
    text='\n'.join(lines)+'\n'
    out=c.ROOT.parent/'output/连续选机差异诊断-v39-2026-11-20.md';out.write_text(text,encoding='utf8')
    (stage/'research/findings.md').write_text(text,encoding='utf8')
    (stage/'research/research-state.yaml').write_text('phase: verified_complete\ntraining_started: false\nsummary: ../summary.json\ncompletion_review: ../completion_review.json\ntraining_decision: ../training_decision.json\n',encoding='utf8')
    log_line='2026-11-20: Completed48 exact v38 replays. Source310 SDPT/processing-work shift reduces queue-phase tardiness; source312 opposite SDPT/SCTM tradeoff increases successful processing work. Added explicitly exploratory successful/repeated-work accounting after all traces, all states retained. No new implementation conflict or training repair confirmed; preserve machine residual/MS1 and target rule-branch learning. No training started.'
    if log_line not in (stage/'research/research-log.md').read_text(encoding='utf8'):
        with (stage/'research/research-log.md').open('a',encoding='utf8') as stream:stream.write('\n'+log_line+'\n')
    analysis=stage/'analysis_source';analysis.mkdir(exist_ok=True)
    for name in ('analyze_machine_sequence_v39.py','report_machine_sequence_v39.py'):shutil.copyfile(c.ROOT/name,analysis/name)
    c.atomic(stage/'analysis_manifest.json',dict(files={str(path.relative_to(stage)):c.sha(path) for path in analysis.iterdir()},
        timing='numerical analysis written during/after registered traces; successful/repeated processing-work decomposition added after full outcomes and marked exploratory'))
    c.atomic(stage/'queue.json',dict(status='complete',phase='verified_complete',report=str(out),new_training_episodes=0))
    print(json.dumps(dict(status='verified_complete',report=str(out),training_started=False),ensure_ascii=False))


if __name__=='__main__':main()
