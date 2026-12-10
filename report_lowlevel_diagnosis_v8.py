"""Paired results and same-state diagnostics; standard library only."""
from pathlib import Path
from collections import defaultdict,Counter
import hashlib,json,statistics
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'experiments/lowlevel_diagnosis_20261103'
REPORT=ROOT.parent/'output/任务机器交叉与探索退化诊断-2026-11-03.md'
FAMILIES=('nominal','breakdown','rework','transport')
NAMES=dict(nominal='新工件到达',breakdown='机器故障',rework='工件返工',transport='模糊运输')
BASE=('MM','LM','ML','LL','MM_ms_off','LM_ms_off')
DRIFT=('late_task','late_machine','late_both','late_norm_only')

def read(path):return json.loads(path.read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def avg(values):return statistics.mean(values)
def collapse(rows):
    data=defaultdict(list)
    for r in rows:data[(r['case_index'],r['seed'])].append(r['ttc'])
    return {k:avg(v) for k,v in data.items()}
def compare(x,y):
    assert x.keys()==y.keys()
    return dict(mean_ttc=avg(x.values()),reference_mean_ttc=avg(y.values()),
        change_pct=(avg(x.values())/avg(y.values())-1)*100,
        mean_paired_change_pct=avg((x[k]/y[k]-1)*100 for k in x),
        wins=sum(x[k]<y[k]-1e-7 for k in x),ties=sum(abs(x[k]-y[k])<=1e-7 for k in x),n=len(x))

def probe_summary(rows):
    result={}
    for role in ('task','machine'):
        p=[v for row in rows for v in row['probes'] if v['role']==role]
        keys=sorted({k for r in p for k in r['conditions']})
        sources={}
        for key in keys:
            data=[r['conditions'][key] for r in p if key in r['conditions']]
            fields=('entropy','normalized_entropy','greedy_probability','raw_l2','clip_fraction','same_greedy')
            sources[key]=dict(states=len(data),**{field:avg(r[field] for r in data if field in r)
                for field in fields if any(field in r for r in data)})
        disagreements={}
        for a,b in (('M','L'),('M','Z'),('M','A'),('M','N'),('M','M_ms_off')):
            data=[r for r in p if a in r['conditions'] and b in r['conditions']]
            if data:disagreements[a+'_'+b]=dict(states=len(data),fraction=avg(
                int(r['conditions'][a]['choice']!=r['conditions'][b]['choice']) for r in data))
        result[role]=dict(states=len(p),conditions=sources,disagreements=disagreements)
    return result

def behavior(rows):
    counts=Counter();sums=Counter()
    for r in rows:counts.update(r['counts']);sums.update(r['sums'])
    n=counts['machine'];t=counts['task'];m=counts['main_machine']
    return dict(counts=dict(counts),ready_fraction=counts['ready_task']/t,
        TS_bound_excluded_fraction=counts['task_candidates_outside_TS_bound']/counts['task_valid_candidates'],
        selected_sdpt=sums['selected_sdpt']/n,selected_sctm=sums['selected_sctm']/n,
        selected_ctm=sums['selected_ctm']/n,selected_own_pt=sums['selected_own_pt']/n,
        selected_seat=sums['selected_seat']/t,
        ms_change_fraction=counts['ms_changes_choice']/m if m else None,
        ms_tie_fraction=counts['ms_top_tie']/m if m else None,
        mean_agv_wait=avg(r['agv_wait'] for r in rows),mean_makespan=avg(r['makespan'] for r in rows))

def main():
    queue=read(OUT/'queue.json');assert queue['status']=='complete'
    assert all(j['status']=='complete' for j in queue['jobs'])
    source_hash=sha(ROOT/'diagnose_lowlevel_v8.py');assert source_hash==queue['source_hash']
    result=dict(status='complete',training_episodes_added=0,schedules=0,endpoint_replays_matched=0,
        preflight_schedules=20,common_grid_instance_pairs=54,families={},
        scope='fixed-checkpoint interventions, one trained seed per source/family; not a retrained algorithm comparison')
    for family in FAMILIES:
        best=read(ROOT/'experiments/paper_state_fix_20261030/results'/family/'seed_50/best/caliber.json')['BEST_EPISODE']
        arms=BASE+(DRIFT if best!=2000 else ())
        costs={};records={}
        for arm in arms:
            rec=read(OUT/family/arm/'results.json')
            assert rec['status']=='complete' and rec['protocol']['source_hash']==source_hash
            assert rec['training_episodes_added']==0 and rec['frozen_normalizers'] and rec['formal_core_unchanged']
            rows=rec['rows'];records[arm]=rows;costs[arm]=collapse(rows)
            assert len(rows)==(24 if family=='nominal' else 30 if family=='transport' else 12)
            assert len({(r['case_index'],r['seed'],r['repeat']) for r in rows})==len(rows)
            assert all(r['done'] and r['original_instance_preserved'] and r['all_physically_finished'] and
                abs(r['ttc']-r['independent_ttc'])<=1e-7 for r in rows)
            result['schedules']+=len(rows)
            if arm in ('MM','LL'):
                assert all(r['original_endpoint_matched'] for r in rows)
                result['endpoint_replays_matched']+=len(rows)
        m={a:avg(values.values()) for a,values in costs.items()}
        task_contrib=((m['MM']-m['LM'])+(m['ML']-m['LL']))/2
        machine_contrib=((m['MM']-m['ML'])+(m['LM']-m['LL']))/2
        assert abs(task_contrib+machine_contrib-(m['MM']-m['LL']))<1e-7
        f=dict(best_episode=best,mean_ttc=m,
            versus_MM={a:compare(v,costs['MM']) for a,v in costs.items()},
            task_given_Lei_machine=compare(costs['LL'],costs['ML']),
            machine_given_Lei_task=compare(costs['LL'],costs['LM']),
            ms_off_given_Lei_task=compare(costs['LM_ms_off'],costs['LM']),
            interaction_ttc=m['LL']-m['LM']-m['ML']+m['MM'],
            symmetric_attribution_ttc=dict(task=task_contrib,machine=machine_contrib,
                interpretation='Averaged two intervention orders for this endpoint difference; not independent training contributions'),
            behavior={a:behavior(rows) for a,rows in records.items()},
            probes={a:probe_summary(records[a]) for a in ('MM','LL')})
        result['families'][family]=f
    assert result['schedules']==732 and result['endpoint_replays_matched']==156
    geometry=read(OUT/'decoder_geometry.json');assert geometry['status']=='passed'
    assert geometry['source_hash']==sha(ROOT/'check_decoder_geometry_v8.py')
    result['decoder_geometry']=geometry
    follow=ROOT/'experiments/v8_followup_20261102'
    for rel,h in read(follow/'comparison_manifest.json')['files'].items():assert sha(ROOT/rel)==h
    frozen=ROOT/'experiments/paper_state_fix_20261030/source_v8'
    for rel,h in read(frozen.parent/'source_v8_hashes.json').items():assert sha(frozen/rel)==h
    result['formal_source_hashes_reverified']=True
    result['analysis_source_hash']=sha(Path(__file__))
    (OUT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    lines=['# 任务、机器交叉与探索退化诊断', '',
        '日期：2026-11-03。新增732次完整诊断排程，另有20次预检；新增训练0回合。正式模型、仿真器及此前正式结果未改。', '',
        '## 当前定位与执行结论', '',
        '当前瓶颈主要定位在主方法机器决策组合：只换成Lei机器策略，四类TTC分别改善19.78%、20.66%、8.55%、20.80%；只换任务策略分别变化-2.83%、-2.74%、+0.24%、+3.46%。这支持优先诊断机器策略及其解码，而不是优先修改任务网络。',
        'MS确实产生约23%至24%的实际最高分并列，关闭它会改善部分场景，但返工反而恶化8.14%；因此不能全局删除MS并称为论文修复。固定项与Min–Max共同限制机器候选选择，单位高斯噪声在权重幅度变大时也会带来更窄的候选探索；这些是已验证机制，尚未唯一归因整个性能差距。',
        '需要限定上一轮“后期策略退化”的解释：此前使用主方法自己的AGV时，故障后期机器替换使TTC上升约9.36%；本轮统一SCTA后却下降0.94%，单换后期归一化下降7.12%。这揭示机器、AGV、归一化的交互，不能声称后期机器actor在任何搭配下都更差，也不能继续把归一化影响一概排除。',
        '故障同状态机器熵由最优检查点约0.604降到后期约0.171，但Lei的候选熵同样较低且表现更好。低熵本身不是错误，当前证据不支持仅靠提高噪声或增加回合解决问题。',
        '本轮没有发现需改动正式方法的计分、物理执行或模型加载错误，所以未重训、未覆盖原模型、未采用测试集上更好的后期或混合检查点作为正式结果。', '',
        '## 下一步约束', '',
        '原论文复现继续保留公开的MS=1、单位高斯及验证集选模型规则。本轮去MS、角色互换、归一化互换都只记为诊断，不能并入正式主方法后沿用同一标签。',
        '后续若研究改进版，应单独登记机器解码并列处理或探索尺度方案，先用原固定验证集及同预算、多个独立训练种子检查稳定性，冻结方案后再做独立测试；不按本轮测试数据挑模型或调整参数。当前阶段不继续追加训练回合。', '',
        '## 范围', '',
        '共同条件：新工件立即释放、AGV固定SCTA。覆盖原27工况，每工况取预先固定的前2个既有测试实例，运输保留5次重复；先对每个工况-实例的运输重复取均值。共同网格54个工况-实例对，每个完整条件78个排程。',
        'M=主方法验证最优检查点，L=Lei验证最优检查点。两字母依次为任务策略和机器策略。每个来源使用自己的保存归一化器；没有把Lei归一化后的状态直接喂给主模型。',
        'MM与LL共156次端点重放逐项匹配上一轮结果；actor推理直接使用冻结actor与原解码函数，省略不会影响动作的critic及关闭后的高层。混合策略是同一检查点干预，不是重训算法，存在策略交互与分布变化。', '',
        '## 交叉替换结果', '',
        '|场景|MM 主任务+主机器|LM Lei任务+主机器|ML 主任务+Lei机器|LL Lei任务+Lei机器|只换任务相对MM|只换机器相对MM|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for family,f in result['families'].items():
        m=f['mean_ttc'];v=f['versus_MM']
        lines.append(f'|{NAMES[family]}|{m["MM"]:.2f}|{m["LM"]:.2f}|{m["ML"]:.2f}|{m["LL"]:.2f}|{v["LM"]["change_pct"]:+.2f}%|{v["ML"]["change_pct"]:+.2f}%|')
    lines += ['', '百分比是同一子集TTC均值之比，负值为改善；不要与原正式全量均值或逐实例SP均值混用。', '',
        '## MS关闭对照与实际并列', '',
        '|场景|主任务+主机器关闭MS相对MM|Lei任务+主机器关闭MS相对LM|MM中MS改变选择|MM中最高分并列|',
        '|---|---:|---:|---:|---:|']
    for family,f in result['families'].items():
        b=f['behavior']['MM']
        lines.append(f'|{NAMES[family]}|{f["versus_MM"]["MM_ms_off"]["change_pct"]:+.2f}%|{f["ms_off_given_Lei_task"]["change_pct"]:+.2f}%|{b["ms_change_fraction"]*100:.2f}%|{b["ms_tie_fraction"]*100:.2f}%|')
    lines += ['', 'MS是按公开超参数保留的固定1，不应仅因本地部分场景变好就从论文主方法中删除。其收益随任务策略与工况变化。', '',
        '## 机器行为变化', '',
        '|场景|MM平均选中自加工时间|ML平均选中自加工时间|MM平均选中CTM|ML平均选中CTM|MM平均选中SDPT优先级|ML平均选中SDPT优先级|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for family,f in result['families'].items():
        a,b=f['behavior']['MM'],f['behavior']['ML']
        lines.append(f'|{NAMES[family]}|{a["selected_own_pt"]:.3f}|{b["selected_own_pt"]:.3f}|{a["selected_ctm"]:.3f}|{b["selected_ctm"]:.3f}|{a["selected_sdpt"]:.3f}|{b["selected_sdpt"]:.3f}|')
    lines += ['', '上述机器行为按实际机器决策次数加权，时间单位min；不是每实例均值。CTM只包含已有负载，自工序时间与运输时间需要另计，低CTM不自动意味着该工件最早完成。', '',
        '## 后期策略与归一化', '',
        '|场景|验证最优回合|仅换ep2000任务相对MM|仅换ep2000机器相对MM|任务机器都换ep2000|仅用ep2000归一化、保留最优actor|',
        '|---|---:|---:|---:|---:|---:|']
    for family,f in result['families'].items():
        if f['best_episode']==2000:
            lines.append(f'|{NAMES[family]}|2000|同一检查点|同一检查点|同一检查点|同一检查点|');continue
        v=f['versus_MM']
        lines.append(f'|{NAMES[family]}|{f["best_episode"]}|{v["late_task"]["change_pct"]:+.2f}%|{v["late_machine"]["change_pct"]:+.2f}%|{v["late_both"]["change_pct"]:+.2f}%|{v["late_norm_only"]["change_pct"]:+.2f}%|')
    lines += ['', '替换actor时带其自身归一化器；“仅归一化”是额外控制。AGV始终SCTA，因此这里不能推论AGV后期变化。各变化存在交互，不能直接相加。', '',
        '## 同状态探索：MM轨迹的机器候选', '',
        '|场景|采样状态数|主方法单位高斯解码熵|原均值×2后解码熵|原均值×4后解码熵|×4后确定性选择一致率|主方法贪心选择概率|Lei候选分布熵|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for family,f in result['families'].items():
        p=f['probes']['MM']['machine'];c=p['conditions']
        lines.append(f'|{NAMES[family]}|{p["states"]}|{c["M"]["entropy"]:.4f}|{c["M_scale_2"]["entropy"]:.4f}|{c["M_scale_4"]["entropy"]:.4f}|{c["M_scale_4"]["same_greedy"]*100:.2f}%|{c["M"]["greedy_probability"]*100:.2f}%|{c["L"]["entropy"]:.4f}|')
    lines += ['', '仅统计多于一个有效候选的状态，每20个对应角色决策取样；MM与LL两种轨迹分别保留，未只选某一方法的有利状态。主方法为每状态128个共同单位高斯样本的经验熵；Lei为categorical精确熵，两者估计方式不同，不能把熵差直接解释为性能差的因果效应。缩放只用于机器同状态诊断，不修改任何排程策略。', '',
        '## 解码几何核查', '',
        '补充材料D(7)明确wTS=5、wMS=1、wAS=5。冻结解码对学习优先级做Min–Max后再加固定项。',
        '当总候选恰为两台且均可用，两类优先级均非退化、分别偏好不同机器时，学习优先级与SCTM相加可形成[1,1]并列；argmax取前一候选。固定SCTM更好的机器排在第一行时，另一个候选无法靠增大权重获得严格优势。',
        f'独立几何夹具中，10,000个随机权重向量全部选择SCTM较好的第一台；{geometry["with_ms_top_tie_fraction"]*100:.2f}%形成并列；交换候选行顺序改变{geometry["with_ms_physical_choice_changed_by_row_permutation"]*100:.2f}%的物理选择，关闭MS后为{geometry["without_ms_physical_choice_changed_by_row_permutation"]*100:.2f}%。这些比例只描述夹具，不是车间实际排程比例；实际并列率见上表。独立NumPy核算覆盖稳定非退化的9,999个权重。',
        '任务端也有设计约束：学习优先级范围不超过1，而TS=5；SEAT比最佳候选低超过0.2的任务无法靠PDR权重取得严格优势。这是当前公式的选择空间约束，不能直接当作实现bug，也不代表移除TS会改善。', '',
        '## 正确性与边界', '',
        '- 732次排程全部实际完成，原始到达时间、交期、权重、工序类型及候选加工时间保持不变；逐工件独立TTC一致。',
        '- 归一化器逐项不变，各模型检查点哈希、原训练代码及冻结仿真器哈希通过核验。没有训练、没有用测试结果重新挑选模型。',
        '- 每方法每场景仍只有一个训练种子。Lei候选编码、critic等是此前已披露的本地定义；本结果不能代替作者改造版精确复现，也不能证明论文结论错误。',
        '- 当前没有确认需要修复的计分、物理仿真或加载错误。机器策略差异可能同时包含解码限制、已学偏好、探索、归一化及训练交互，不能只凭交叉替换断言单一根因。', '',
        '原始数据与汇总：fjsp_agv/experiments/lowlevel_diagnosis_20261103/；源代码快照在source目录。此前正式结果保持原样。']
    REPORT.write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps({f:{'means':r['mean_ttc'],'machine_change':r['versus_MM']['ML']['change_pct'],
        'task_change':r['versus_MM']['LM']['change_pct']} for f,r in result['families'].items()},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
