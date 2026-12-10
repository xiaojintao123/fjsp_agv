"""Audit saved results and report current reproduction status without published-score targets."""
from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/paper_state_fix_20261030'
OLD=ROOT/'experiments/reference_alignment_20261029'
LABELS=dict(nominal='新工件到达',transport='模糊运输',breakdown='机器故障',rework='返工')
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert all(sha(STAGE/'source_v8'/k)==v for k,v in read(STAGE/'source_v8_hashes.json').items())
    assert all(sha(ROOT/k)==v for k,v in read(STAGE/'protected_v7_results.json').items())
    rows=[]; schedules=0
    for family,label in LABELS.items():
        folder=STAGE/'results'/family
        train=folder/'seed_50'
        h=[json.loads(x) for x in (train/'history.jsonl').read_text().splitlines()]
        vals=[json.loads(x) for x in (train/'validation.jsonl').read_text().splitlines()]
        assert [x['episode'] for x in h]==list(range(1,2001))
        assert all(x['done'] and np.isfinite(x['ttc']) for x in h)
        cal=read(train/'best/caliber.json')
        assert cal['METHOD_VERSION']==8 and cal['MACHINE_STATE_SF5_PAPER']
        row=dict(family=family,label=label,episodes=len(h),best_episode=cal['BEST_EPISODE'],
            first_validation=vals[0]['mean_ttc'],best_validation=min(v['mean_ttc'] for v in vals),
            last_validation=vals[-1]['mean_ttc'],evaluation_status='pending')
        if (folder/'results.json').exists():
            r=read(folder/'results.json');m=np.asarray(r['models']['50']['ttc']);b=np.asarray(r['baseline_ttc'])
            mr=np.asarray(r['model_ttc_repeats']);br=np.asarray(r['baseline_ttc_repeats'])
            shape=(12,5) if family=='nominal' else ((3,10) if family=='transport' else (6,10))
            repeats=5 if family=='transport' else 1
            assert r['all_completed'] and r['source_hash']==cal['SOURCE_HASH']
            assert m.shape==shape and b.shape==(shape[0],10,shape[1])
            assert mr.shape==(*shape,repeats) and br.shape==(shape[0],10,shape[1],repeats)
            assert np.isfinite(mr).all() and np.isfinite(br).all() and (m>0).all()
            np.testing.assert_allclose(m,mr.mean(axis=-1),rtol=0,atol=1e-8)
            np.testing.assert_allclose(b,br.mean(axis=-1),rtol=0,atol=1e-8)
            sp=(b-m[:,None,:])/m[:,None,:]*100
            np.testing.assert_allclose(sp,np.asarray(r['models']['50']['sp']),rtol=0,atol=1e-8)
            old=read(OLD/'results'/family/'results.json');ob=np.asarray(old['baseline_ttc']);om=np.asarray(old['models']['50']['ttc'])
            np.testing.assert_allclose(b,ob,rtol=0,atol=1e-8)
            count=mr.size+br.size;schedules+=count
            row.update(evaluation_status='complete',mean_ttc=float(m.mean()),mean_baseline_ttc=float(b.mean()),
                wins=int((b>m[:,None,:]).sum()),pairs=b.size,beats_all_rules_instances=int((m<b.min(axis=1)).sum()),
                instances=m.size,repetitions=repeats,mean_sp=float(sp.mean()),schedules=count,
                change_vs_previous_version_pct=float((m.mean()/om.mean()-1)*100),baseline_unchanged=True)
        rows.append(row)
    status='complete' if all(r['evaluation_status']=='complete' for r in rows) else 'partial_evaluation'
    audit=dict(status=status,episodes=8000,completed_test_schedules=schedules,source_hashes_valid=True,
        old_results_unchanged=True,checks='episode completeness; saved SF5; result dimensions, finite values, repeat means, SP and v7 baseline equality',families=rows)
    replay_path=STAGE/'independent_cost_replay.json'
    if replay_path.exists():
        replay=read(replay_path)
        assert replay['status']=='passed' and len(replay['checks'])==8
        audit['independent_cost_replay']=dict(status='passed',schedules=8,scope=replay['scope'])
    (STAGE/'validation_v8.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf8')
    lines=['# v8训练与评估核实','', '核实日期：2026-10-31。本文比较当前模型与本项目规则、上一版本，不与论文数值比接近程度。','',
        f'四类模型各2000回合，共8000回合，训练全部完成。正式测试已核实{schedules}/3630个排程。','',
        '| 场景 | 最佳验证回合 | 测试平均TTC | 对十规则胜出配对 | 相对v7平均TTC变化 | 测试状态 |',
        '|---|---:|---:|---:|---:|---|']
    for r in rows:
        lines.append(f'| {r["label"]} | {r["best_episode"]} | '+(f'{r["mean_ttc"]:.2f} | {r["wins"]}/{r["pairs"]} | {r["change_vs_previous_version_pct"]:+.2f}% | 完成 |' if r['evaluation_status']=='complete' else '— | — | — | 待补评估 |'))
    lines+=['','TTC越低越好。胜出配对是每个实例分别与每条规则比较；模糊运输先取每实例5次TTC均值。不是独立训练种子的胜率。',
        '', '新到达与模糊运输验证曲线整体下降；返工最佳验证出现在第2000回合。故障模型最佳验证出现在第100回合，随后验证值没有持续改善，不能称四类都已稳定收敛。各类目前仍只有一个训练种子。',
        '', '原流程在故障评估阶段失败，原故障日志为空，无法从日志断言具体原因；当时完成5/6组。返工评估随后被流程停止。'+('缺失评估现已补齐。' if status=='complete' else '缺失评估正在补跑。')+'补评估不增加训练回合、不更改模型或冻结定义。原失败状态已保留。',
        '', '已验证冻结源码指纹、v7历史结果指纹、8000条训练记录、检查点SF5配置。对已完成结果重新检查了实例/重复维度、有限数值、重复均值、SP计算和v7规则成绩不变。完整通过不等于取得作者仿真器；候选范围、FCFS时间戳、SEAT符号、运输网格等此前登记的不确定项仍保留。',
        '', '下一步：补齐故障/返工评估后，优先进行同一冻结环境下的奖励消融，再补10模型解码消融。GP及四类DRL对比仍未完成。']
    out=ROOT.parent/'output/v8训练结果核实-2026-10-31.md'
    if 'independent_cost_replay' in audit:
        lines+=['', '额外独立抽查已通过：四类各取一个正式测试实例，分别重放模型和R1，共8个完整排程；确认所有工件实际送达成品区，以Σw·max(0,C−D)独立逐工件求和，结果与执行返回值及保存的TTC一致。该抽查支持成本计算和结果可重现性，不构成对整个仿真器所有路径的穷尽证明。']
    out.write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(audit,ensure_ascii=False))
if __name__=='__main__':main()
