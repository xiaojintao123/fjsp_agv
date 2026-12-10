"""Write reviewed conclusions and an immutable result manifest; no simulation."""
import json
import statistics as st
import subprocess
from pathlib import Path

import factorial_mechanism_v47 as c

NAMES = {
    'hard_shared': '原分母＋共享裁剪',
    'hard_block': '原分母＋分块裁剪',
    'floor_shared': '分母下限0.01＋共享裁剪',
    'floor_block': '分母下限0.01＋分块裁剪',
}


def mdtable(head, rows):
    return '\n'.join(['|'+'|'.join(head)+'|', '|'+'|'.join(['---']*len(head))+'|']+
                     ['|'+'|'.join(map(str, r))+'|' for r in rows])


def main():
    c.verify(); c.prior.verify()
    result = c.read(c.STAGE/'summary.json')
    review = c.read(c.STAGE/'independent_review.json')
    detail = c.read(c.STAGE/'group_effects.json')
    controls = c.read(c.STAGE/'training_controls.json')
    assert result['status'] == 'complete' and review['status'] == 'verified_complete'
    assert c.read(c.STAGE/'queue.json')['status'] == 'complete'
    assert controls['critic_noise_all_paired'] and controls['source_helpers_unchanged']
    assert review['new_training_episode_attempts'] == 240
    assert review['summary_sha256'] == c.sha(c.STAGE/'summary.json')
    comps = result['comparisons']
    admitted = [r for r in comps if r['arm'] != 'hard_shared' and r['passes']]
    if admitted:
        lead = ('本轮满足预先门槛的候选设置为：'+
                '、'.join(NAMES[r['arm']] for r in admitted)+
                '。这仅是候选策略20回合局部对照的结果，尚未证明正式Gaussian版的2000回合性能差距得到解决。')
    else:
        lead = ('四组新增训练和独立TTC评估已完成；三种改动均未通过预先锁定的实用门槛。'
                '原硬Min-Max和共享裁剪确实造成候选版的梯度放大与残差梯度压缩，但本轮没有证据把它们认定为可稳定修复TTC的单一根因。')
    table = mdtable(
        ['候选版设置', '起点TTC', '20回合终点TTC', '终点相对原设置', '起点相对原设置', '学习差中之差', '胜/配对', '门槛'],
        [[NAMES[r['arm']], f"{r['initial_ttc']:.2f}", f"{r['final_ttc']:.2f}",
          f"{r['final_change_pct']:+.2f}%", f"{r['initial_change_pct']:+.2f}%", f"{r['learning_DID']:+.2f}",
          f"{r['wins']}/{r['pairs']}", '参照' if r['arm']=='hard_shared' else ('通过' if r['passes'] else '未通过')]
         for r in comps])
    seeds = mdtable(['设置', '来源', '终点TTC', '终点相对原设置', '学习差中之差'],
        [[NAMES[r['arm']], s['seed'], f"{s['final_ttc']:.2f}", f"{s['final_change_pct']:+.2f}%", f"{s['learning_DID']:+.2f}"]
         for r in comps for s in r['per_seed']])
    gates = mdtable(['设置', '终点至少降低3%', '至少2来源改善', '最差退化≤2%', '总体学习DID<0', '至少2来源学习DID<0'],
        [[NAMES[r['arm']]]+['是' if v else '否' for v in r['gate'].values()] for r in comps if r['arm']!='hard_shared'])
    formal = mdtable(['正式Gaussian版MS', '平均TTC', '相对MS=1', '胜/平/配对', '自身访问状态中改变选择/机器调用'],
        [[r['MS'], f"{r['mean_ttc']:.2f}", f"{r['change_pct']:+.2f}%", f"{r['wins']}/{r['ties']}/{r['pairs']}",
          f"{r['shadow_choice_changes']}/{r['shadow_calls']}"] for r in result['formal_MS']])
    formal_seeds = mdtable(['MS', '正式模型来源', 'TTC相对MS=1'],
        [[r['MS'], s['seed'], f"{s['change_pct']:+.2f}%"] for r in result['formal_MS'] for s in r['per_seed']])
    formal_strata=mdtable(['MS', '可选机器数/参与归一化机器数', '调用数', '相对MS1改选数'],
        [[setting,k,v['calls'],v['changes']] for setting,rr in detail['formal_MS_strata'].items() for k,v in sorted(rr.items())])
    gradients = []
    budget = []
    for arm in c.ARMS:
        clips=[]
        for seed in c.SEEDS:
            folder=c.folder(arm,seed)
            updates=[json.loads(s) for s in (folder/'updates.jsonl').read_text(encoding='utf8').splitlines() if s.strip()]
            history=[json.loads(s) for s in (folder/'history.jsonl').read_text(encoding='utf8').splitlines() if s.strip()]
            clips += [p for u in updates for p in u['machine_clip']]
            budget.append([NAMES[arm], seed, len(history), sum(r['decisions'] for r in history), len(updates),
                           sum(sum(u['steps'].values()) for u in updates), sum(u['steps']['machine'] for u in updates)])
        gradients.append([NAMES[arm], f"{st.median(p['norm'] for p in clips):.3f}",
                          f"{st.median(p['rule_fraction'] for p in clips)*100:.4f}%",
                          f"{st.median(p['residual_factor'] for p in clips):.3f}"])
    gradient_table=mdtable(['设置', '裁剪前梯度范数中位数', '规则梯度能量占比中位数', '残差裁剪系数中位数'], gradients)
    budget_table=mdtable(['设置', '来源', '训练回合', '决策数', 'MUC次数', '全部actor优化步', '机器actor优化步'], budget)
    intervals=mdtable(['设置', '终点变化描述性区间', '学习DID描述性区间'],
        [[NAMES[a], f"[{r['final_change_pct'][0]:+.2f}%, {r['final_change_pct'][1]:+.2f}%]",
          f"[{r['learning_DID'][0]:+.2f}, {r['learning_DID'][1]:+.2f}]"] for a,r in detail['descriptive_intervals'].items()])
    effects=result['factorial']
    formal_nonbase=[r for r in result['formal_MS'] if r['MS']!=1.]
    formal_text='；'.join(f"MS={r['MS']}时TTC变化{r['change_pct']:+.2f}%，三个来源分别为"+
                         '/'.join(f"{s['change_pct']:+.2f}%" for s in r['per_seed']) for r in formal_nonbase)+'。'
    upper=next(r for r in result['formal_MS'] if r['MS']==1.001)
    two=detail['formal_MS_strata']['1.001']['2/2']
    frozen=c.ROOT/'experiments/machine_decoder_fix_20261103/source_v9/train_mappo.py'
    mechanism=f'''已确认的底层设置有两个不同作用。机器硬Min-Max的极小range会放大候选分数梯度；随后整actor范数1裁剪把残差梯度一起缩小。这条链解释数值现象，但2×2实际训练没有支持它是本轮TTC差距的主要可修复因素。

原正式版的另一个机制是“硬Min-Max＋固定MS=1＋并列时按加权PDR选择”。两个机器参与归一化时，非退化的PDR优先级被压成接近0/1；与同样0/1的SCTM冲突时，MS=1位于并列边界。将MS提至1.001后，在2/2状态下改选{two['changes']}/{two['calls']}（{two['changes']/two['calls']*100:.2f}%），全体机器调用中改选{upper['shadow_choice_changes']/upper['shadow_calls']*100:.2f}%，平均TTC却上升{upper['change_pct']:.2f}%，36/36排程退化。它解释“为何SCTM纠偏在这些状态中受抑制”，但不能据此认定抑制就是复现差距的原因；这次越过边界的干预表现更差。

对应冻结代码为[归一化分母]({frozen.as_posix()}:146)、[固定调整项]({frozen.as_posix()}:209)、[机器并列规则]({frozen.as_posix()}:252)和[共享范数1裁剪]({frozen.as_posix()}:743)。三候选状态仍有连续的中间优先级，不能将两候选的结论泛化成所有机器状态都不受MS影响。'''
    group_rows = mdtable(['设置', '分组维度', '分组值', '配对数', '终点相对原设置', '学习DID'],
        [[NAMES[r['arm']], r['dimension'], r['value'], r['pairs'], f"{r['final_change_pct']:+.2f}%", f"{r['learning_DID']:+.2f}"]
         for r in detail['groups'] if r['arm']!='hard_shared' and r['dimension']!='seed'])
    text=f'''# 底层设置隔离核查 v47：实际训练与TTC结果

{lead}

本报告区分两条证据：候选版（v41基线）的归一化/裁剪2×2新增训练，以及原正式Gaussian版（v25）MS边界的冻结模型推理。候选版的梯度路径不能直接解释原Gaussian版全部训练现象。TTC越低越好，负的变化率代表改善。

{mechanism}

## 候选版：只改机器分母与裁剪

{table}

hard沿用原加权机器PDR的硬Min-Max；floor只将该聚合的分母设为max(range+1e-12,0.01)，range<1e-6仍用原退化分支。没有改变候选属性的逐列归一化。shared是整机器actor范数1裁剪；block是规则与其余残差参数各范数1裁剪。MS=1、TS=5、AS=5、sigma=1及其他设置固定。

“学习差中之差”=(本臂终点−本臂起点)−(原设置终点−原设置起点)，负值表示本轮学习变化相对更好。floor在训练前就改变了前向策略，因此它的终点变化同时包含即时策略变化和后续学习；DID也不是完整的中介识别。分块裁剪的起点排程与同分母共享裁剪逐项相同。

{seeds}

预先门槛为：终点平均降低至少3%，至少两个来源改善、最差来源退化不超过2%；若声称改善学习，还须总体DID与至少两个来源DID为负。没有根据测试结果调整门槛、分母下限、回合数或来源。

{gates}

20回合学习变化的分母主效应为{effects['denominator_learning_effect']:+.2f} TTC，裁剪主效应为{effects['clipping_learning_effect']:+.2f} TTC，交互为{effects['learning_interaction']:+.2f} TTC。这些是本轮局部处理的平均效应，不是整篇论文性能差距的分解。

## 已定位的数值机制及其限度

{gradient_table}

梯度放大与共享裁剪压低残差梯度是实际存在的局部机制；它们是否改善TTC，以前面的终点与DID对照为准。不能把梯度范数下降、残差步长增加或v44的方差下降直接称作排程改善。v45条件价值基线没有接入本轮。

分块裁剪还改变允许的总梯度范数（理论上最多sqrt(2)）。本轮各来源中位数约1.001–1.002，个别步更高；实际总范数与对等总范数下的残差分配对照保存在training_controls.json。因此本实验识别的是“分块裁剪这项完整处理”，不能再细分为纯分组与纯总预算的独立效果。

## 正式Gaussian版：MS=1附近的实际机器选择与TTC

{formal}

{formal_text}

{formal_seeds}

{formal_strata}

这是原seed90/91/92第2000回合正式模型在两个新实例、全部六工况下的108条推理排程。只对原机器分数加入(MS−1)×SCTM特征×logit_scale，原加权PDR并列规则及其他设置保留；通过864个保存状态的独立选择器预检。MS=1是原实现端点。原模型、配置与观测RMS没有写回。

“改变选择”是在每个MS分支自身访问的状态上，与MS=1选择器作对照；分支轨迹已经不同，该比例不是配对轨迹上的因果贡献率。这里没有对相应MS重新训练，所以不能把推理改善或退化推断为长期训练的收益。

记录范围偏差：预注册文字提出记录首次/全部选择变化及TTC，实际冻结worker记录了全部调用与改选计数、候选结构分层及TTC，没有保存首次分歧所在的决策位置。因此不能报告首次分歧时刻；本轮不追加排程补记，也不将计数当作完整轨迹因果识别。

## 预算与有效性复核

三个历史post-MUC来源410/411/412，四臂分别从相同的actor、critic、Adam、PopArt、noise和观测RMS继续20回合，共240个新增训练episode。首回合预检已计入20回合，额外预检episode为0。所有模型完成训练并锁定起点/终点哈希后才打开测试；只评固定0和20回合，没有选择最佳模型。每个模型在两个新实例、六工况下测试，同分母共享起点缓存，共216条唯一候选测试排程（288条逻辑记录）。

{budget_table}

各臂均4次MUC；相同episode预算下，轨迹长度和实际minibatch优化步数略有不同，上表完整保留。全部actor共{review['new_actor_optimizer_steps']}步，critic共{review['new_critic_optimizer_steps']}步。每次更新前的真实机器行为概率复算通过；最终待更新缓存独立复算的最大log-prob误差为{review['final_pending_density_max_error']:.3g}，小于预定1e-4。周期critic噪声跨臂逐位相同，检查了全部输入/源文件哈希、checkpoint恢复与测试前锁定、工作负载指纹配对、物理完工与独立TTC。

保留原学习率horizon与原序列5e-5→2.5e-5→1e-5、gamma/lambda、PopArt、MUC6400/batch512/8epochs、原critic噪声逻辑及AGV残差关闭定义。训练世界148001–148020、测试148101/148102及正式模型推理149101/149102预先固定。本轮训练世界顺序是局部诊断协议，并非作者训练轨迹。没有扩大为2000回合重新训练，没有替换正式模型。

## 分组与不确定性

{group_rows}

{intervals}

上述区间是固定六工况下，对三个已有策略来源与两个实例簇做2000次重采样的描述性2.5%–97.5%分位数，仅用于展示敏感性；来源与实例簇都很少，不具有可靠总体覆盖保证，也不用于改变预定门槛。36个配对排程不是36个独立训练seed。

## 可追溯材料

计划与源代码在运行前冻结并提交。plan.json的SHA256为`{c.sha(c.STAGE/'plan.json')}`。summary.json保留全部主对照、主效应和正式模型结果；group_effects.json保留分组和描述性区间；training_controls.json保留梯度分配、最终缓存概率和噪声复核；independent_review.json独立读取checkpoint、缓存和逐项TTC重新计算汇总。原始训练/推理结果在training/与formal/，最终manifest.json列出产物哈希。复核脚本只读已有状态，没有新增训练或排程。
'''
    c.REPORT.write_text(text,encoding='utf8')
    (c.STAGE/'research/findings.md').write_text(text,encoding='utf8')
    (c.STAGE/'research/research-state.yaml').write_text('phase: verified_complete\nformal_models_replaced: false\nnew_training_episodes: 240\n',encoding='utf8')
    log=c.STAGE/'research/research-log.md'
    log.write_text(log.read_text(encoding='utf8')+'\nCompleted all fixed-budget training and both evaluation tracks. No added episodes, seed/model selection or formal model replacement. Independently reviewed endpoint effects and pending probabilities.\n',encoding='utf8')
    sources=c.STAGE/'review_source';sources.mkdir(exist_ok=True)
    for name in ['review_factorial_mechanism_v47.py','detail_factorial_mechanism_v47.py','finish_factorial_mechanism_v47.py']:
        (sources/name).write_bytes((c.ROOT/name).read_bytes())
    (c.STAGE/'final_report.md').write_bytes(c.REPORT.read_bytes())
    c.verify();c.prior.verify()
    excluded={'manifest.json','completion_review.json'}
    manifest={str(p.relative_to(c.STAGE)).replace('\\','/'):c.sha(p)
              for p in sorted(c.STAGE.rglob('*'))
              if p.is_file() and '.git' not in p.relative_to(c.STAGE).parts and p.name not in excluded}
    c.atomic(c.STAGE/'manifest.json',dict(status='complete',files=manifest,report_path=str(c.REPORT),report_sha256=c.sha(c.REPORT)))
    c.atomic(c.STAGE/'completion_review.json',dict(status='verified_complete',plan_sha256=c.sha(c.STAGE/'plan.json'),
        manifest_sha256=c.sha(c.STAGE/'manifest.json'),report_sha256=c.sha(c.REPORT),
        independent_review_sha256=c.sha(c.STAGE/'independent_review.json'),source_inputs_unchanged=True,
        protocol_reporting_deviations=['formal_MS_first_divergence_decision_index_not_recorded; aggregate_and_stratified_changes_retained'],
        new_training_episodes=240,candidate_unique_test_schedules=216,formal_inference_schedules=108,
        formal_models_replaced=False))
    # Keep full numeric checkpoints on disk; version compact evidence and their manifest hashes.
    paths=[str(p.relative_to(c.STAGE)) for p in c.STAGE.rglob('*')
           if p.is_file() and '.git' not in p.relative_to(c.STAGE).parts and p.suffix in {'.json','.jsonl','.md','.yaml','.py'}]
    subprocess.run(['git','-C',str(c.STAGE),'add','--',*paths],check=True)
    subprocess.run(['git','-C',str(c.STAGE),'commit','--quiet','-m','research(results): reviewed fixed-budget factorial TTC and formal MS sensitivity'],check=True)
    print(json.dumps(dict(status='verified_complete',report=str(c.REPORT),admitted=[r['arm'] for r in admitted],
                          completion_sha256=c.sha(c.STAGE/'completion_review.json')),ensure_ascii=False))


if __name__=='__main__':main()
