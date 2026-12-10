"""Evidence-bounded synthesis of the completed exact historical PPO audit."""
import json
import shutil
import machine_ppo_audit_v40 as c


def main():
    c.verify();s=c.read(c.STAGE/'summary.json');review=c.read(c.STAGE/'completion_review.json')
    assert review['status']=='verified_complete'
    by=s['by_seed'];positive=all(r['whole_update_records']['all_effective']['means']['after_adv_p_delta']>0 for r in by.values())
    lines=['# 机器头真实PPO更新审计（v40，2026-11-20）','',
        '重放注意力候选seed310、312、311的第291—300回合，共30个已记录训练回合、9轮实际MUC更新及36条已有验证。三个数值终点均精确匹配：actor、critic、优化器、PopArt、噪声、RMS、待更新缓存、问题循环及所有随机数状态。历史、update指标、validation逐条一致。', '',
        f'本轮在隔离副本上执行了{s["copied_machine_actor_steps"]}个机器actor步、同数机器critic步；所有角色合计{s["copied_all_actor_steps"]}个actor步、同数critic步。这些是原更新的重放计算。0新增训练回合、0正式模型优化器步，正式模型没有替换。', '',
        '## 优势与实际概率变化', '',
        '以下按每轮完整更新前后的同一缓存输入比较，只计活动且有至少两台可选机器的状态。标准化优势为正时希望提高已采样动作概率，为负时希望降低。用mean(A×Δp)衡量总体方向；它不是TTC收益。', '',
        '| 来源 | 有效缓存记录 | mean(A×Δp) | 个体同向比例 | 个体反向比例 | 完整机器选择变化 |',
        '|---|---:|---:|---:|---:|---:|']
    for seed in c.SEEDS:
        r=by[str(seed)]['whole_update_records']['all_effective'];m=r['means']
        lines.append(f'|{seed}|{r["rows"]}|{m["after_adv_p_delta"]:+.6g}|{m["after_aligned"]:.2%}|{m["after_opposed"]:.2%}|{m["full_choice_changed"]:.2%}|')
    lines+=['',
        ('三个来源的完整更新总体优势加权概率变化均为正，未见普遍的优势反号或采样概率/更新概率不一致。' if positive else
         '至少一个来源的整体优势加权概率变化不为正，需要结合裁剪目标、熵、共享参数和Adam状态进一步区分，不能直接把个体反向变化判为代码错误。'),
        '个体状态经常与自己的优势方向不一致：参数被很多样本共享，并受其他样本、Adam动量、熵和PPO裁剪共同作用；不能要求每个状态都同向。', '',
        '## 实际小批量目标与部件变化', '',
        'PPO目标包含实际裁剪surrogate与原熵项；数值增加对应actor损失下降。下面的小批量计数包含8轮重复使用缓存的暴露次数，不是独立样本数。', '',
        '| 来源 | 机器actor步数 | 目标改善的步数 | 平均目标变化 | 规则输出径向能量占比 | 梯度被裁剪的步数 |',
        '|---|---:|---:|---:|---:|---:|']
    for seed in c.SEEDS:
        r=by[str(seed)]
        lines.append(f'|{seed}|{r["copied_machine_actor_steps"]}|{r["actor_objective_improved_steps"]}|{r["mean_actor_objective_change"]:+.6g}|{r["rule_output_radial_energy_share"]:.2%}|{r["gradient_clipped_steps"]}|')
    lines+=['','| 来源 | 完整更新后完整选择变化 | 仅更换prior的影子变化 | 仅更换残差的影子变化 | prior自身argmax变化 |',
        '|---|---:|---:|---:|---:|']
    for seed in c.SEEDS:
        m=by[str(seed)]['whole_update_records']['all_effective']['means']
        lines.append(f'|{seed}|{m["full_choice_changed"]:.2%}|{m["rule_only_choice_changed"]:.2%}|{m["residual_only_choice_changed"]:.2%}|{m["prior_choice_changed"]:.2%}|')
    lines+=['',
        '影子比较固定相同输入、候选和掩码，交叉旧/新prior与旧/新残差；query/embed/score的变化均归入残差路径。它们具有相互作用，比例不能相加成归因，更不等同于TTC因果收益。规则输出“径向”包含放大与缩小，也不能只凭能量占比认定策略不学习排序。', '',
        '## 候选结构与SDPT/SCTM冲突', '',
        '可用候选数与归一化候选数分别计数；故障机器可能仍属于归一化范围。SDPT最高分集合与SCTM最高分集合完全不相交定义为冲突，不按结果选状态。', '',
        '| 来源 | 可用/归一化候选 | 有效缓存记录 | mean(A×Δp) | prior影响概率的覆盖率 | 仅prior影子选择变化 | 完整选择变化 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for seed in c.SEEDS:
        groups=by[str(seed)]['whole_update_records']
        for key in ('2/2','2/3','3/3'):
            if key not in groups:continue
            r=groups[key];m=r['means']
            coverage=m['rule_only_aligned']+m['rule_only_opposed']
            lines.append(f'|{seed}|{key}|{r["rows"]}|{m["after_adv_p_delta"]:+.6g}|{coverage:.2%}|{m["rule_only_choice_changed"]:.2%}|{m["full_choice_changed"]:.2%}|')
    lines+=['',
        '“prior影响概率的覆盖率”指固定旧残差、仅更换更新后prior时，abs(A×Δp)>1e-10的缓存记录比例。它是功能变化探针，不能直接等同于局部梯度为零或不为零；共享参数也能通过其他状态的更新改变该状态。', '',
        '**2/2结构的规则概率影响覆盖率仅为3.42%—6.89%，3/3结构为99.65%—99.68%。因此薄弱点更集中在低候选数状态的规则学习覆盖，而不是整个机器头没有更新排序。** seed311的2/2子集完整更新mean(A×Δp)为-0.000883，同时它的整体为+0.001746，提示应检查分组之间的共享更新干扰；这个子集负值本身不证明实现错误。', '',
        '| 来源 | 冲突状态中实际采样的偏好 | 有效缓存记录 | 平均标准化优势 | mean(A×Δp) |',
        '|---|---|---:|---:|---:|']
    for seed in c.SEEDS:
        groups=by[str(seed)]['whole_update_records']
        for key,label in (('conflict_sampled_SDPT','SDPT最优'),('conflict_sampled_SCTM','SCTM最优')):
            if key not in groups:continue
            r=groups[key];m=r['means']
            lines.append(f'|{seed}|{label}|{r["rows"]}|{m["advantage"]:+.6g}|{m["after_adv_p_delta"]:+.6g}|')
    lines+=['',
        '这里的优势来自原训练的共同奖励与各角色critic，不是“选择该机器就能减少多少TTC”的反事实标签。与v39的SDPT/SCTM权衡诊断应结合解释，不能直接移植不同状态下的TTC变化。', '',
        '## 联合信用分配描述', '',
        '| 来源 | 机器/任务原始GAE相关性 | 机器/AGV原始GAE相关性 | 机器/AGV优势正负一致率 |',
        '|---|---:|---:|---:|']
    for seed in c.SEEDS:
        j=by[str(seed)]['joint_raw_advantages']
        lines.append(f'|{seed}|{j["task"]["mean_correlation"]:.6f}|{j["agv"]["mean_correlation"]:.6f}|{j["agv"]["mean_sign_agreement"]:.2%}|')
    lines+=['',
        '共同回报使GAE高度相关并不自动构成实现错误；本表只能说明当前信用信号的角色区分情况，不能证明换奖励、改gamma或改MS有效。', '',
        '## 复核与解释边界', '',
        '逐步核对更新所用logp与真实前向输出；在每个真实更新开始时，由缓存奖励/value重算GAE、PopArt缩放和实际优势标准化，与更新函数中的优势张量一致。另以独立递推检查全部9个缓存的原始GAE及PopArt统计，核对实际采样的机器掩码和MS特征列。每个实际更新前缓存、机器参数/优化器/噪声/PopArt/RNG以及更新后状态均保留。', '',
        '末期窗口不覆盖完整训练史：source310本轮为第300回合，而v39用selected200；历史训练的AGV残差开启，v39诊断关闭。本轮固定的是更新探针内的同一输入坐标，历史收集RMS仍按原流程运行并精确复现，不能把它写成整段训练冻结RMS。', '',
        '实际更新只覆盖窗口内当时抽到的训练工况，不等同于六种故障工况的全量学习审计。下面保留全部9轮的工况及缓存大小：', '',
        '| 来源 | 实际更新回合 | 更新编号 | Jnew | Ag | 缓存行数 |','|---|---:|---:|---:|---:|---:|']
    for r in s['audited_update_cases']:
        case=r['problem']['case']
        lines.append(f'|{r["seed"]}|{r["episode"]}|{r["update"]}|{case["jnew"]}|{case["Ag"]}|{r["buffer_rows"]}|')
    lines+=['',
        '本轮没有新的TTC干预或独立测试，也没有修复方案的配对短训，因此没有证明缩小Lei差距或恢复论文整体领先效果。', '',
        '## 后续决定', '',
        '先结合分层结果判断具体瓶颈。若总体PPO方向与优势一致，不能再仅凭排序变化率低就改学习率、裁剪、MS或直接增加回合；需要区分局部规则饱和、其他状态的共享更新干扰，以及共同回报与局部TTC收益的错配。任何具体改动需单独固定概率/采样与损失定义，通过一致性检查后再做等预算配对短训。本审计不自动训练或推广模型。', '',
        '完整指标：`fjsp_agv/experiments/machine_ppo_audit_20261120/summary.json`。每轮实际更新的输入/输出与逐步观察保存在`replays/seed_*/update_*`，所有历史结果和负结果保留。']
    path=c.ROOT.parent/'output/机器头真实PPO优势与排序更新审计-v40-2026-11-20.md'
    text='\n'.join(lines)+'\n';path.write_text(text,encoding='utf8')
    (c.STAGE/'research/findings.md').write_text(text,encoding='utf8')
    (c.STAGE/'research/research-state.yaml').write_text('phase: verified_complete\nnew_training_started: false\nsummary: ../summary.json\ncompletion_review: ../completion_review.json\n',encoding='utf8')
    note='2026-11-20: All3 historical windows and9 scheduled PPO updates passed exact numeric endpoint/history/update/validation gates. Original models unchanged. Saved actual machine update inputs/post states and complete-case advantage/probability/component-ranking analysis;30 recorded episodes and36 recorded validation schedules replayed,0 new training episodes. No efficacy repair promoted.'
    log=c.STAGE/'research/research-log.md'
    if note not in log.read_text(encoding='utf8'):
        with log.open('a',encoding='utf8') as stream:stream.write('\n'+note+'\n')
    target=c.STAGE/'analysis_source';target.mkdir(exist_ok=True)
    for name in ('analyze_machine_ppo_v40.py','report_machine_ppo_v40.py'):shutil.copyfile(c.ROOT/name,target/name)
    c.atomic(c.STAGE/'analysis_manifest.json',dict(files={str(p.relative_to(c.STAGE)):c.sha(p) for p in target.iterdir()}))
    c.atomic(c.STAGE/'audit_decision.json',dict(status='no_training_repair_promoted',
        whole_update_advantage_weighted_probability_positive_for_all_sources=positive,
        evidence='actual historical updates can change rule and full rankings; low-cardinality strata need separate coverage/interference analysis',
        rule_probability_effect_coverage={seed:{key:r['whole_update_records'][key]['means']['rule_only_aligned']+r['whole_update_records'][key]['means']['rule_only_opposed'] for key in ('2/2','2/3','3/3')} for seed,r in by.items()},
        next='prioritize a controlled test of the machine rule learning channel in2/2 SDPT/SCTM-conflict states, separating direct local sensitivity from updates caused by other states; do not infer a TTC gain from surrogate improvement',
        retained=['MS1','machine residual','existing paper reward and state definitions','formal models and Lei'],
        new_training_episodes=0,formal_optimizer_steps=0,formal_models_replaced=False,
        caveat='attention candidate training window291-300 with AGV residual on; not full history of source310 selected200 or v39 residual-off distribution'))
    c.atomic(c.STAGE/'queue.json',dict(status='complete',phase='verified_complete',report=str(path),new_training_episodes=0))
    print(json.dumps(dict(status='verified_complete',report=str(path)),ensure_ascii=False))


if __name__=='__main__':main()
