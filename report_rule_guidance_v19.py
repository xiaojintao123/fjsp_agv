"""Summarize completed, immutable read-only decoder observations."""
from pathlib import Path
import json,statistics as st
import audit_rule_guidance_v19 as a

def pct(x):return f'{100*x:.2f}%'
def run():
    a.verify();root=a.STAGE;result=a.read(root/'results.json');plan=a.read(root/'plan.json')
    env_sources={rel:dict(main_sha256=a.sha(a.ROOT/'experiments/reference_optimization_20261103/source_v10'/rel),
        Lei_sha256=a.sha(a.ROOT/'experiments/paper_state_fix_20261030/source_v8'/rel))
        for rel in ('env/shop_env.py','env/job.py','env/machine.py','env/agv.py','env/rescheduling.py')}
    assert all(v['main_sha256']==v['Lei_sha256'] for v in env_sources.values())
    a.write(root/'environment_source_equality.json',env_sources)
    a.write(root/'paper_definition_ambiguities.json',dict(
        SEAT=dict(prose='smallest EATP first',printed_equations_19_20='positive normalization of EATP',
            current_implementation='smallest EATP first, following the prose',
            interpretation_previously_registered='output/修正环境定义与重训协议-2026-10-29.md',
            direction_changed_this_audit=False,simultaneously_satisfies_both=False),
        EATP_index='literal_eq6; previously registered',
        machine_exact_tie_resolution='learned_pdr; author does not disclose a tie rule',
        Lei_candidate_encoding='locally completed; author E-6 does not specify its fields or encoder'))
    cache=[a.read(root/'cache'/f'{m}_{s}.json') for m in ('A','B','Lei') for s in (84,85,86)]
    live=a.read(root/'live/A_all_probes.json');gold=a.read(root/'live_main.json')['schedules'][0]
    rows={r:live['roles'][r][gold['roles'][r]['n']:] for r in a.ROLES}
    summary={r:a.summarize(x) for r,x in rows.items()}
    a.write(root/'diagnostic_only_summary.json',dict(roles=summary,golden_replays_excluded=True,
        per_model_cache_state_counts={f'{v["method"]}/{v["training_seed"]}':{r:len(v['roles'][r]['rows']) for r in a.ROLES} for v in cache}))
    out=['# 规则引导与候选输入核查（v19，2026-11-10）','',
        '本轮没有新增训练、优化器更新、选模或算法定义变更。检查9个冻结模型（A/B/Lei各3个seed）的已有训练缓存，并对A84、Lei84各完成6种故障工况的只读观察排程；另各做1次既有结果的精确重放。','',
        '## 核查结论','',
        '1. 未发现本次覆盖范围内偏离已登记解释的规则打分、调整系数、特征列或派工选择新冲突。但论文SEAT文字与式(19)/(20)存在此前已登记的方向冲突，不能声称当前实现同时逐字满足所有公式，也不能声称所有仿真定义已与作者代码独立核实。',
        '2. 机器规则引导存在明确的边界：两台真实候选都可用时，MS=1与Min–Max的组合容易形成精确并列；当前learned_pdr并列处理会保留网络原来的倾向。此现象已在六个主模型缓存和完整排程中观察到，属于公开公式与本地并列定义的交互，不等于已证实的作者实现冲突。',
        '3. 六个主模型在缓存状态上的机器平均原始权重均更偏向SDPT；论文Fig.9描述的是更偏向SCTM。这是可核实的行为差异，尚不是TTC差距的因果证明。',
        '4. 双方候选字段来源一致，但Lei额外使用非线性候选编码，critic还获得暂存统计。作者未披露相应细节，当前不能断言本地Lei错误，也不能仅凭排名删除它的特征。','',
        '## 1. 已通过的检查与边界','',
        '- 现有v14/v16源文件、方案和checkpoint清单校验通过；9个选定checkpoint未重选。',
        '- 主方法与Lei的15个候选特征、状态、掩码函数，经AST逐函数比较全部相同。相同函数不代表两种策略产生的任务池、状态分布或归一化快照相同。',
        '- 两版shop_env/job/machine/agv/rescheduling五个底层仿真文件逐字节相同；Lei在其上额外应用高层暂存/释放适配器。',
        '- 所观察主方法状态均采用task-only Sigmoid、Min–Max聚合、固定TS/MS/AS=5/1/5。',
        '- 用独立NumPy公式重算主方法得分，并核对实际float32解码与候选有效性。',
        '- SEAT参考特征遵循已登记的正文“最小EATP优先”。原文同时说SEAT的SV是EATP，而式(19)/(20)写正向归一化；该符号冲突此前已在2026-10-29协议中记录，本次从PDF局部渲染再次核对，没有按当前排名切换方向。',
        '- 完整排程中另从当前工件、机器队列和AGV对象重新组装候选属性与归一化特征，未调用原score_pdr函数组装参考特征。',
        '- 这次特征重组仍使用共享的剩余工量、名义运输和AGV预测原语；并未重新实现全部事件仿真。CR的processing_reference6与EATP的literal_eq6仍是既有明确记录的解释。',
        '- 两个带观察器的既有实例重放，TTC与工作负载指纹和v16结果完全一致。观察前后actor/critic参数、归一化统计均保持不变。','',
        '## 2. 完整排程中的实际作用','',
        '下表只含新诊断seed78000的6种故障工况、主方法A84；不包含精确重放。每次反事实仅在同一个状态重算选择，没有把反事实动作送入仿真。','',
        '|角色|实际决策数|调整项改变无调整时的选择|网络改变纯调整规则的首选|最终最高分精确并列|',
        '|---|---:|---:|---:|---:|']
    for r,cn in [('task','任务'),('machine','机器'),('agv','AGV')]:
        s=summary[r];out.append(f'|{cn}|{s["n"]}|{pct(s["adjustment_changes_choice"]["rate"])}|{pct(s["actor_changes_first_pure_rule_choice"]["rate"])}|{pct(s["exact_final_tie"]["rate"])}|')
    s=summary['machine'];two=s['two_real_two_valid']
    out+=['',f'在{two["n"]}次“两台真实候选且都可用”的机器决策中，MS=1改变MS=0选择的次数为{two["adjustment_changes"]}；发生最高分精确并列{two["exact_ties"]}次。',
        '',f'完整排程的主方法得分独立重算最大误差：任务{summary["task"]["score_reference_max_error"]["maximum"]:.3g}、机器{summary["machine"]["score_reference_max_error"]["maximum"]:.3g}、AGV{summary["agv"]["score_reference_max_error"]["maximum"]:.3g}。',
        '', '这些频率反映选择机制，不是规则对TTC的因果贡献，也不能据此把MS改大、删掉SDPT或替换论文的MS=1。','',
        '## 3. 为什么两台机器时调整可能失效','',
        '若网络归一化得分为[1,0]，而SCTM优先级为[0,1]，则MS=1后的总分为[1,1]。当前learned_pdr使用网络加权得分解并列，最终仍选择第一台机器，等价于这次没有改变原选择。若网络和SCTM本来同向，调整也不会改变选择。',
        '', '这个推导适用于恰好两台真实候选均有效、两项均非退化的情况。三台真实候选、故障候选参与归一化、退化极差和浮点边界需要分别看，不能推广为“MS永远没有用”。论文Algorithm 1只给出选最高优先级，未公开并列细则。',
        '', '## 4. 跨六个主模型的缓存结果','',
        '选定冻结网络在已有训练缓存状态上前向推理，每角色最多240个均匀间隔状态。缓存保留采样当时的归一化状态，部分B模型选定检查点早于缓存回合，因此这部分是离线诊断，不能当作相应模型的在策略分布、跨seed性能比较或收敛证明。完整排程A84使用其检查点自带的归一化快照。','',
        '|模型|机器状态数|MS改变选择|精确并列|两台真实可用状态/MS改变次数|平均SURM权重|平均SDPT权重|平均SCTM权重|',
        '|---|---:|---:|---:|---|---:|---:|---:|']
    for v in cache:
        if v['method']=='Lei':continue
        rr=v['roles']['machine']['rows'];s=v['roles']['machine']['summary'];two=s['two_real_two_valid']
        weights=[st.mean(r['raw_weights'][j] for r in rr) for j in range(3)]
        out.append(f'|{v["method"]}{v["training_seed"]}|{s["n"]}|{pct(s["adjustment_changes_choice"]["rate"])}|{pct(s["exact_final_tie"]["rate"])}|{two["n"]}/{two["adjustment_changes"]}|'+ '|'.join(f'{x:.3f}' for x in weights)+'|')
    count=sum(len(v['roles'][r]['rows']) for v in cache for r in a.ROLES)
    out+=['',f'缓存共检查{count}个角色状态。A86/B86最新快照的AGV缓存为空，本次缓存表保留为空；这两个模型没有被移除，任务/机器使用非空缓存，AGV机制另有完整A84排程观察。所有逐状态明细保存在cache目录。',
        '', '## 5. 候选信息的实际差别','',
        '|项目|主方法|本地Lei|',
        '|---|---|---|',
        '|角色状态字段|任务27/机器20/AGV25维|低层同样字段；各自训练得到的归一化快照|',
        '|任务候选|五种PDR+SEAT，供固定规则解码|同样6列，供非线性候选编码器|',
        '|机器候选|SURM/SDPT/SCTM，额外复制SCTM作为固定调整列|同样三种PDR，供非线性候选编码器|',
        '|候选打分|状态→5/3/3规则权重→归一化加权和+固定调整|状态→32维query；候选→32维embedding；点积后分类选择|',
        '|AGV|动态规则加权+固定SCTA调整|固定SCTA|',
        '|critic|27维SF1–SF4+噪声|31维+噪声；多4维暂存工件统计|',
        '|高层|无暂存/释放agent|store/release_all；释放时点与保障规则为本地定义|',
        '', '主方法的候选优先级参与最终解码，但并非逐行输入actor；Lei的候选特征经过可学习编码。字段同源不等于两种模型使用信息的方式相同。',
        '', '额外候选编码可能削弱作者所描述的Lei探索困难，额外critic统计也可能影响训练。但这仍是待验证假设，作者E-6没有公开这些细节。本次没有改小Lei网络、删除PDR字段、删除暂存观测或改变释放规则。',
        '', '## 6. 后续顺序','',
        '1. 当前没有足以触发正式重训的新实现冲突，保留全部现有结果。',
        '2. 如继续定位，优先针对MS精确并列做固定模型的敏感性对照，并把learned_pdr、固定首项与SCTM解并列分别命名；主结果定义不根据测试排名替换。固定模型效果不能当作重新训练后的算法效果。',
        '3. Lei候选编码与高层输入需要作者代码或回复进一步确认。缺乏依据时维持现有强基线，另做透明敏感性实验，不以主方法是否领先为修改标准。',
        '4. 只有确认语义冲突，或预登记的固定模型/短训验证支持改善后，再决定受影响的重训范围。','',
        '## 复核文件','',
        '- 本次方案：`experiments/rule_guidance_audit_20261110/plan.json`及`plan_lock.json`。',
        '- 机器可读总结果：同目录`results.json`、`diagnostic_only_summary.json`。',
        '- 缓存状态：`cache/*.json`；完整排程观察：`live/*_all_probes.json`；可复核并列实例位于A_all_probes.json的tie_examples。',
        '- 核查程序：`audit_rule_guidance_v19.py`；报告程序：`report_rule_guidance_v19.py`。',
        '- 原论文：Algorithm 1、式(5)–(20)、Table II、Fig.9、V-F；补充材料D与E-6。','']
    dest=a.ROOT.parent/'output/规则引导与候选输入核查-v19-2026-11-10.md'
    dest.write_text('\n'.join(out),encoding='utf8')
    a.write(root/'completion_audit.json',dict(status='passed',training_episodes_added=0,optimizer_steps=0,
        frozen_models=9,cached_role_states=count,new_diagnostic_schedules=12,golden_replays=2,
        source_and_checkpoints_verified=True,normalizers_and_parameters_unchanged=True,
        diagnostic_fingerprints_paired=True,report=str(dest),report_sha256=a.sha(dest),
        report_script_sha256=a.sha(__file__)))
    print(str(dest));print(json.dumps(summary,indent=2))

if __name__=='__main__':run()
