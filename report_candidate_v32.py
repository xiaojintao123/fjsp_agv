"""All-seed paired analysis, with both selected and final checkpoints retained."""
import statistics
import candidate_common_v32 as c


def main():
    import numpy as np
    plan=c.verify()
    all_results={}
    for label in ('selected','final'):
        data={arm:[c.read(c.folder(arm,seed)/f'test_{label}.json') for seed in plan['training_seeds']] for arm in c.ARMS}
        for index,seed in enumerate(plan['training_seeds']):
            signature=[(r['case_index'],r['seed'],r['workload_fingerprint']) for r in data['original'][index]['rows']]
            for arm in c.ARMS:
                rows=data[arm][index]['rows']
                assert len(rows)==len(plan['cases'])*len(plan['test_seeds'])
                assert all(r['done'] for r in rows)
                assert [(r['case_index'],r['seed'],r['workload_fingerprint']) for r in rows]==signature
        arrays={arm:np.asarray([[r['ttc'] for r in item['rows']] for item in values]) for arm,values in data.items()}
        rng=np.random.default_rng(132)
        indices=rng.integers(0,len(plan['training_seeds']),size=(10000,len(plan['training_seeds'])))
        means={arm:dict(mean_ttc=float(a.mean()),training_seed_means=a.mean(1).tolist(),
                   cases=[dict(case=case,mean_ttc=float(a[:,[r['case_index']==ci for r in data[arm][0]['rows']]].mean()))
                          for ci,case in enumerate(plan['cases'])]) for arm,a in arrays.items()}
        comparisons={}
        for candidate,reference in [('attention','original'),('attention','Lei'),('attention','direct_pdr'),('direct_pdr','original')]:
            a,b=arrays[candidate],arrays[reference]
            boot=(a[indices].mean((1,2))/b[indices].mean((1,2))-1)*100
            comparisons[f'{candidate}_vs_{reference}']=dict(ttc_change_pct=float((a.mean()/b.mean()-1)*100),
                paired_wins=int((a<b-1e-7).sum()),paired_ties=int((abs(a-b)<=1e-7).sum()),
                paired_total=int(a.size),seed_changes_pct=((a.mean(1)/b.mean(1)-1)*100).tolist(),
                seed_bootstrap_percentile_95=np.percentile(boot,[2.5,97.5]).tolist(),
                uncertainty_limit='Only 3 training seeds; bootstrap interval is descriptive and coarse.')
        all_results[label]=dict(means=means,comparisons=comparisons)
    # Gate uses development validation, never these held-out outcomes. It only
    # supports considering a full-budget confirmation, not declaring dominance.
    dev={a:[c.read(c.folder(a,s)/'selection.json')['refs']['selected']['mean_ttc'] for s in plan['training_seeds']] for a in c.ARMS}
    seed_changes=[(x/y-1)*100 for x,y in zip(dev['attention'],dev['original'])]
    gain=(statistics.mean(dev['attention'])/statistics.mean(dev['original'])-1)*100
    lei_gap=(statistics.mean(dev['attention'])/statistics.mean(dev['Lei'])-1)*100
    gate=gain<=-3 and sum(x<0 for x in seed_changes)>=2 and lei_gap<=5
    summary=dict(status='complete',pilot_only=True,models=12,training_episodes=3600,
        results=all_results,development=dict(means={k:statistics.mean(v) for k,v in dev.items()},
            attention_vs_original_pct=gain,attention_vs_Lei_pct=lei_gap,seed_changes_pct=seed_changes),
        full_training_candidate_gate=gate,full_training_started=False,
        no_universal_superiority_claim=True,all_results_retained=True)
    c.atomic(c.STAGE/'summary.json',summary)
    lines=['# 规则引导候选注意力 MAPPO：三 seed 配对短训（v32）','',
        '这是基于 Li2025 的方法改进实验，不能作为原论文逐项复现结果。原版和本地 Lei 均保留。',
        '四种方法 × 三个新训练 seed × 300 回合；相同六种故障工况和未参与选模的新测试实例。',
        '选模规则：第 200、300 回合中固定验证 TTC 最低者；同时完整报告第 300 回合。','']
    for label in ('selected','final'):
        lines += [f'## {label}','', '| 方法 | 平均 TTC |','|---|---:|']
        for arm,row in all_results[label]['means'].items():lines.append(f'| {arm} | {row["mean_ttc"]:.2f} |')
        lines+=['','| 配对比较 | TTC 变化 | 胜 / 总数 |','|---|---:|---:|']
        for name,row in all_results[label]['comparisons'].items():
            lines.append(f'| {name} | {row["ttc_change_pct"]:+.2f}% | {row["paired_wins"]}/{row["paired_total"]} |')
        lines+=['']
    lines += [f'开发集完整训练候选门槛：{"通过" if gate else "未通过"}。未自动开始正式长训。',
        '三个训练 seed 的区间仅供描述；短训不能证明完整预算或全部四类动态场景的领先。',
        '全部明细、负结果、训练曲线和 selected/final 检查点均保留。','',
        '文献与本地定义见 research/literature/survey.md 和 research/protocol.md。']
    report=c.ROOT.parent/'output/候选注意力改进配对短训-v32-2026-11-18.md'
    report.parent.mkdir(exist_ok=True)
    report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with (c.RESEARCH/'research-log.md').open('a',encoding='utf-8') as stream:
        stream.write(f'\n- Pilot finished. Development gate={gate}; all held-out outcomes retained in summary.json.\n')
    (c.RESEARCH/'findings.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (c.RESEARCH/'research-state.yaml').write_text('phase: pilot_complete\nfull_training_started: false\nsummary: ../summary.json\n',encoding='utf-8')
    print(str(report),flush=True)


if __name__=='__main__':main()
