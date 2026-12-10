from collections import defaultdict
from pathlib import Path
from statistics import mean
import json


def analyze(root):
    root=Path(root)
    complete=json.loads((root/'complete.json').read_text(encoding='utf-8'))
    rows=[json.loads(s) for s in (root/'evaluation.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    training=[json.loads(s) for s in (root/'training.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    if len(rows)!=complete['evaluation_rows']:raise ValueError('Incomplete evaluation; no final ranking')
    if len(training)!=18 or any(not r['valid'] for r in rows+training):raise ValueError('Missing/invalid run')
    grouped=defaultdict(list)
    for r in rows:grouped[(r['phase'],r['scenario'],r['method'])].append(r)
    summaries=[]
    for (phase,sc,method),rr in sorted(grouped.items()):
        days=[r['makespan_working_days'] for r in rr]
        summaries.append({'phase':phase,'scenario':sc,'method':method,'rows':len(rr),
                          'mean_days':mean(days),'min_days':min(days),'max_days':max(days),
                          'mean_external_person_minutes':mean(r['external_person_minutes'] for r in rr),
                          'min_external_person_minutes':min(r['external_person_minutes'] for r in rr),
                          'max_external_person_minutes':max(r['external_person_minutes'] for r in rr)})
    rule_index={(r['phase'],r['scenario'],r['data_seed'],r['method']):r for r in rows if r['method']!='worker_ppo'}
    paired=[]
    for r in rows:
        if r['method']!='worker_ppo':continue
        ref=rule_index[(r['phase'],r['scenario'],r['data_seed'],'earliest_finish')]
        change=(ref['makespan_productive_minutes']-r['makespan_productive_minutes'])/ref['makespan_productive_minutes']*100
        paired.append({'phase':r['phase'],'scenario':r['scenario'],'data_seed':r['data_seed'],
                       'training_seed':r['training_seed'],'gain_percent_vs_earliest_finish':change})
    paired_summary=[]
    for phase,sc in sorted({(r['phase'],r['scenario']) for r in paired}):
        rr=[r for r in paired if (r['phase'],r['scenario'])==(phase,sc)]
        values=[r['gain_percent_vs_earliest_finish'] for r in rr]
        paired_summary.append({'phase':phase,'scenario':sc,'mean_gain_percent':mean(values),
                               'min_gain_percent':min(values),'max_gain_percent':max(values),
                               'strict_wins':sum(x>1e-7 for x in values),'ties':sum(abs(x)<=1e-7 for x in values),
                               'losses':sum(x<-1e-7 for x in values),'paired_rows':len(values)})
    result={'complete':complete,'training_rows':len(training),'evaluation_rows':len(rows),
            'all_resource_checks_valid':True,'maximum_probability_replay_error':max(r['probability_replay_error'] for r in training),
            'summaries':summaries,'paired_vs_earliest_finish':paired_summary,
            'scope':'Exploratory short-budget simulation pilot; two held-out data seeds per test condition, three training seeds; no statistical dominance or real-factory benefit claimed. S0 is duplicated; S1 only permutes worker labels over the same factor multiset and is an isomorphic control, not independent physical cases.',
            'failures_retained':'Initial attempt stopped on floating-event resource release bug; original training logs and failed trajectory retained in sibling worker_extension_pilot_20261123.'}
    (root/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['工人选择扩展仿真：数据、修复与短训筛查','日期：2026-11-23','',
           '本报告是模板派生仿真，个人效率和缺勤均为人工设定，不是现场测量。',
           '新增参数不改变原工作簿；原表哈希在protocol.json记录。原论文主模型和历史结果保留。',
           '', '一、已运行预算',
           '3个训练seed（610/611/612），各6回合。每回合保留165道工序，需求基数由21缩小为2。',
           '验证数据seed9100/9101，测试9200/9201，需求基数3；原规模检查S3/9300/基数21。',
           '固定同一任务派工规则，仅学习工人组合；比较负荷均衡、最快完工、可用性优先三种规则。',
           '只报告末回合，不按测试结果选模。排程耗时包含仿真，不是纯网络推理耗时。',
           '', '二、场景与数据定义',
           'S0：同质工人，无缺勤；S1：仅效率差异；S2：仅计划缺勤；S3：效率+缺勤。',
           'S4：在S3基础上允许冲压/焊装每工序至多3名外协，属于物理容量变化，单独报告。',
           '各班组时间系数0.8至1.2，均值1，按数据seed打乱；组加工时长由组内最慢系数决定。',
           '每班组1名员工有1至2个已知计划缺勤工作日；不得跨缺勤区间加工。',
           '未添加变体路线、多能工资格、疲劳、学习曲线、运输和能耗机制。案例里的这些字段不等于本轮已启用。',
           '前置关系沿用现有编译器的1:1非消耗进度边，不称为真实BOM；物料按件、日产量上限等假设保留。',
           '', '三、结果（单位：工作日）']
    for s in summaries:
        lines.append(f"{s['phase']} {s['scenario']} {s['method']}: 均值{s['mean_days']:.6f}，范围[{s['min_days']:.6f},{s['max_days']:.6f}]，记录{s['rows']}条")
    lines.extend(['','四、学习策略相对最快完工规则的配对改善（正值更好）'])
    for p in paired_summary:
        lines.append(f"{p['phase']} {p['scenario']}: 平均{p['mean_gain_percent']:.4f}%，胜/平/负={p['strict_wins']}/{p['ties']}/{p['losses']}")
    lines.extend(['','五、已修正的实现问题',
      'TTC修正为max(0,C-D)，负值另记lateness；终检产出按实际完成时刻分配，避免把开工顺序误当完工顺序。',
      '首次训练在seed611第6回合由独立检查发现设备超用：事件端点相差约1e-12分钟，旧epsilon逻辑提前释放未来资源。现按真实事件时刻释放，检查器不放宽。失败记录完整保留。',
      '新增回归测试，原测试保留；结果只采用修正后完整重跑的r2。',
      '', '六、结论边界',
      '不同工人组合的实际加工时长已能不同，说明动作具有可观测后果；这不自动等于学到了更好的长期排程。',
      '是否超过强规则按上面配对结果判定，不以超过某方法作为预设结果。',
      '仅两个测试数据seed；S0为同一物理控制，S1只置换工人编号与固定效率集合，为同构控制，均不作为两个独立物理工况。S2/S3/S4才有不同缺勤时段/效率对应关系。',
      '资源可行与交期可行分开：工序全量日期仍可能违反；原12个订单共享GX165的EDD分配是模型假设。',
      '原规模只有一个S3数据实例，三模型结果不能替代多实例或现场独立验证。',
      '不把S4扩容带来的改善归因于学习算法，也不将缩量训练结果直接当全年真实排程收益。'])
    lines.extend(['','七、原规模S3的全部seed结果（避免平均值掩盖外协差异）'])
    for r in rows:
        if r['phase']=='full_scale':
            lines.append(f"{r['method']} seed={r.get('training_seed','rule')}: {r['makespan_working_days']:.6f}工作日，外协{r['external_person_minutes']:.3f}人分钟，全量工序交期违反{r['operation_due_misses']}项，等权订单拖期{r['order_ttc_minutes']}分钟")
    lines.extend(['外协使用是事后观察的次指标，本轮没有以外协成本为训练目标；不能事后改称多目标优化成功。',
                  '原规模学习模型与最快规则为两平一负，尚未证明稳定领先。效率差异让动作有后果，但“有信号”不等于“有长期优势”。'])
    (root/'筛查报告.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
    print(json.dumps({'complete':complete,'paired':paired_summary},ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':
    import sys
    analyze(sys.argv[1])
