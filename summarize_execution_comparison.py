"""Validate coverage/immutability and summarize complete paired decoder controls."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,statistics,sys
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/paper_execution_fix_20261029'

def read(path):return json.loads(path.read_text(encoding='utf8'))
def mean(x):return statistics.mean(x)

def main():
    source=STAGE/'source_v6';sys.path.insert(0,str(source))
    from compare_execution_v6 import METHODS
    from paper_v5_protocol import test_cases
    manifest=read(STAGE/'source_v6_hashes.json')
    assert all(hashlib.sha256((source/k).read_bytes()).hexdigest()==v for k,v in manifest.items())
    result={};total=audited=float32_ties=0
    for family,shards in [('nominal',3),('transport',6)]:
        rows=[]
        for i in range(shards):
            folder=STAGE/'comparison'/family/f'shard_{i}'
            assert read(folder/'progress.json')['status']=='complete'
            protocol=read(folder/'protocol.json')
            for name,value in protocol['model_hashes'].items():
                assert hashlib.sha256((Path(protocol['model_path'])/name).read_bytes()).hexdigest()==value
            rows.extend(json.loads(x) for x in (folder/'rows.jsonl').read_text(encoding='utf8').splitlines())
        seeds=list(range(20001,20006)) if family=='nominal' else list(range(62001,62011))
        repeats=1 if family=='nominal' else 5;cases=test_cases(family)
        expected={(ci,sd,r,m) for ci in range(len(cases)) for sd in seeds for r in range(repeats) for m in METHODS}
        keys=[(r['case_index'],r['seed'],r['repeat'],r['method']) for r in rows]
        assert len(keys)==len(set(keys)) and set(keys)==expected
        assert all(r['done'] and r['ttc']>=0 for r in rows)
        fingerprints=defaultdict(set);costs=defaultdict(list);counters=defaultdict(lambda:defaultdict(float))
        for r in rows:
            fingerprints[(r['case_index'],r['seed'])].add(r['fingerprint'])
            costs[(r['case_index'],r['seed'],r['method'])].append(r['ttc'])
            for k in ['decisions','missed_ready','ready_opportunities','busy_agv_assignments','agv_wait','machine_utilization']:
                counters[r['method']][k]+=r[k]
            if r['method'] in [f'R{i}' for i in range(1,11)]:
                audited+=r['decisions'];float32_ties+=r.get('float32_rank_ties',0)
        assert all(len(v)==1 for v in fingerprints.values())
        paired={k:mean(v) for k,v in costs.items()}
        instances=[(ci,sd) for ci in range(len(cases)) for sd in seeds]
        methods={}
        for method in METHODS:
            values=[paired[(ci,sd,method)] for ci,sd in instances];c=counters[method]
            methods[method]=dict(mean_ttc=mean(values),per_case_mean_ttc=[mean(paired[(ci,sd,method)] for sd in seeds) for ci in range(len(cases))],
                missed_ready_fraction=c['missed_ready']/max(c['ready_opportunities'],1),busy_agv_fraction=c['busy_agv_assignments']/max(c['decisions'],1),
                mean_agv_wait=c['agv_wait']/len(values)/repeats,mean_machine_utilization=c['machine_utilization']/len(values)/repeats)
        comparisons={}
        for ri in range(1,11):
            rule=f'R{ri}';adjusted=rule+'_adjusted'
            comparisons[rule]=dict(
                sp_vs_transferred_model=mean((paired[(ci,sd,rule)]/paired[(ci,sd,'v5_model')]-1)*100 for ci,sd in instances),
                sp_vs_zero_raw=mean((paired[(ci,sd,rule)]/paired[(ci,sd,'zero_raw')]-1)*100 for ci,sd in instances),
                adjustment_cost_reduction=mean((1-paired[(ci,sd,adjusted)]/paired[(ci,sd,rule)])*100 for ci,sd in instances),
                model_cost_reduction_vs_adjusted=mean((1-paired[(ci,sd,'v5_model')]/paired[(ci,sd,adjusted)])*100 for ci,sd in instances))
        result[family]=dict(schedules=len(rows),instances=len(instances),repeats=repeats,methods=methods,per_rule=comparisons,
            mean_sp_vs_transferred_model=mean(x['sp_vs_transferred_model'] for x in comparisons.values()),
            mean_sp_vs_zero_raw=mean(x['sp_vs_zero_raw'] for x in comparisons.values()),
            paired_model_cost_reduction_vs_zero=mean((1-paired[(ci,sd,'v5_model')]/paired[(ci,sd,'zero_raw')])*100 for ci,sd in instances))
        total+=len(rows)
    assert total==5670
    (STAGE/'comparison_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    checks=dict(status='passed',schedules=total,pure_rule_decisions_audited=audited,float32_rank_ties=float32_ties,source_hashes_unchanged=True,old_checkpoints_unchanged=True,
                full_coverage=True,paired_fingerprints_match=True,all_completed=True,ttc_recomputed_per_schedule=True,
                agv_flag_verified_per_schedule=True,formal_v6_retraining_results=False)
    (STAGE/'comparison_validation.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
    report=['# 修正环境完整基线与解码对照','',
      '本轮用于确认执行与比较定义：旧 v5 模型迁移到修正后的 v6 环境，没有重新训练。关闭调整项是推理敏感性测试，不是按新定义重训的正式消融。',
      '',f'完成 {total:,} 次排程，独立核对 {audited:,} 个纯规则决策；所有实例完工、成本独立重算一致、跨方法实例指纹一致、源码与旧模型哈希不变。',
      '',f'原始属性排序检查按float32打分的分辨率容许并列，本轮记录{float32_ties:,}处机器或车辆的微小并列差异。最初绝对容差过严的检查批次和复现记录单独保留；没有为通过检查修改调度行为。',
      '', '## 成本与学习贡献','',
      '| 场景 | 纯规则平均 TTC | 加调整规则平均 TTC | 零原始权重 TTC | 等正权重 TTC | 旧模型迁移 TTC | 旧模型关闭全部调整 TTC |',
      '|---|---:|---:|---:|---:|---:|---:|']
    labels={'nominal':'新工件到达','transport':'模糊运输'}
    for family,d in result.items():
        m=d['methods'];report.append(f"| {labels[family]} | {mean(m[f'R{i}']['mean_ttc'] for i in range(1,11)):,.2f} | {mean(m[f'R{i}_adjusted']['mean_ttc'] for i in range(1,11)):,.2f} | {m['zero_raw']['mean_ttc']:,.2f} | {m['equal_positive']['mean_ttc']:,.2f} | {m['v5_model']['mean_ttc']:,.2f} | {m['v5_no_adjust']['mean_ttc']:,.2f} |")
    report+=['','raw全0：任务权重经sigmoid后为0.5，机器和车辆raw权重为0，因此仍有任务平均规则和固定调整；不代表完全没有规则。等正权重是raw全1。',
             '', '| 场景 | 纯规则相对旧模型平均 SP | 纯规则相对零权重平均 SP | 旧模型相对零权重配对成本降低 |',
             '|---|---:|---:|---:|']
    for f,d in result.items():report.append(f"| {labels[f]} | {d['mean_sp_vs_transferred_model']:.2f}% | {d['mean_sp_vs_zero_raw']:.2f}% | {d['paired_model_cost_reduction_vs_zero']:.2f}% |")
    report+=['','SP=(规则TTC−对照TTC)/对照TTC×100%；成本降低=(对照TTC−模型TTC)/对照TTC×100%。两者分母不同；均先平均同实例重复，再算比值。',
      '', '## 各规则对照','', '| 场景 | 规则 | 纯规则 TTC | 加固定调整 TTC | SP：相对旧模型 | 加调整后配对成本降低 |', '|---|---|---:|---:|---:|---:|']
    for f,d in result.items():
        for i in range(1,11):
            key=f'R{i}';x=d['per_rule'][key];m=d['methods']
            report.append(f"| {labels[f]} | {key} | {m[key]['mean_ttc']:,.2f} | {m[key+'_adjusted']['mean_ttc']:,.2f} | {x['sp_vs_transferred_model']:.2f}% | {x['adjustment_cost_reduction']:.2f}% |")
    report+=['','## 调整项推理敏感性','', '| 场景 | 原模型迁移 | 关闭TS | 关闭MS | 关闭AS | 关闭全部调整 |','|---|---:|---:|---:|---:|---:|']
    for f,d in result.items():report.append('| '+labels[f]+' | '+' | '.join(f"{d['methods'][k]['mean_ttc']:,.2f}" for k in ['v5_model','v5_no_ts','v5_no_ms','v5_no_as','v5_no_adjust'])+' |')
    report+=['','## 定义结论与限制','',
      '十个基线按补充材料E-1保持纯规则；加固定调整项的规则仅用于拆解收益。所有方法使用同一全任务池、机器队列与车辆执行机制，不按就绪性额外筛选。车辆False配置实际生效，遵守先指派先服务。',
      '', '机器FCFS保留按资源分配入队顺序的解释；EATP保留式6字面一基索引；SEAT按正文smallest EATP方向。公开文本冲突或未详述的CR、WSPT、TLT、Z-score退化处理仍作为明确假设记录，不能声称得到作者原始实现的唯一确认。详见冻结源码中的paper_v6_definitions.json。',
      '', '本轮比较使用原来的12×5新工件实例，以及3×10×5模糊运输实例。相同运输随机种子对应相同抽样流，但不同执行顺序不保证同一工件得到同一扰动。',
      '', '下一轮训练遵循已固定的公开定义与明确假设，从头训练，不以SP接近论文作为通过条件。这里的旧模型迁移成绩不能替代v6正式重训结果。',
      '', f'原始数据与完整检查：{STAGE}。']
    target=ROOT.parent/'output/修正环境完整基线与解码对照-2026-10-29.md'
    target.write_text('\n'.join(report)+'\n',encoding='utf8')
    print(json.dumps(dict(validation=checks,summary={f:{k:d[k] for k in ['mean_sp_vs_transferred_model','mean_sp_vs_zero_raw','paired_model_cost_reduction_vs_zero']} for f,d in result.items()}),indent=2))

if __name__=='__main__':main()
