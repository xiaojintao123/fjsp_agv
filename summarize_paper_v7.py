"""Export final v7 results only after complete, audited testing of all four models."""
from pathlib import Path
import hashlib,json,statistics
from zipfile import ZipFile
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parent; STAGE=ROOT/'experiments/reference_alignment_20261029'

def read(p):return json.loads(p.read_text(encoding='utf8'))

def main():
    manifest=read(STAGE/'source_v7_hashes.json')
    assert all(hashlib.sha256((STAGE/'source_v7'/k).read_bytes()).hexdigest()==v for k,v in manifest.items())
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    with ZipFile('C:/Users/15971/Desktop/supp1-3520381.docx') as z:doc=ET.fromstring(z.read('word/document.xml'))
    tables=doc.findall('.//w:tbl',ns)
    def table(i):return [[''.join(t.text or '' for t in c.findall('.//w:t',ns)) for c in r.findall('w:tc',ns)] for r in tables[i].findall('w:tr',ns)]
    nominal=table(2)[1:]; dist=table(3)
    paper={f:statistics.mean(float(v.split('/')[0]) for r in rr for v in r[3:]) for f,rr in [('nominal',nominal),('breakdown',dist[2:8]),('rework',dist[9:15]),('transport',dist[16:19])]}
    summary={}; count=0
    report=['# 参考代码对齐后的 v7 实验','',
        '每类从头训练seed 50一个模型、2000回合，固定验证集选模。采用物理送达FCFS解释，保留完整任务池和纯规则基线；这仍是公开论文的重建实现，作者原始实例与代码未取得。','',
        '| 场景 | 本次SP | 论文SP | 差距/百分点 | 规则平均TTC | 模型平均TTC |','|---|---:|---:|---:|---:|---:|']
    labels=dict(nominal='新工件到达',transport='模糊运输',breakdown='机器故障',rework='工件返工')
    for family in ('nominal','transport','breakdown','rework'):
        folder=STAGE/'results'/family; data=read(folder/'results.json'); model=data['models']['50']; cal=read(folder/'seed_50/best/caliber.json')
        assert data['all_completed'] and cal['METHOD_VERSION']==7 and data['source_hash']==cal['SOURCE_HASH']
        assert cal['MACHINE_QUEUE_MODE']=='arrival_fcfs' and cal['DECODE_FILTER_ORDER']=='after_priority'
        history=[json.loads(x) for x in (folder/'seed_50/history.jsonl').read_text(encoding='utf8').splitlines()]
        assert len(history)==2000 and all(x['done'] for x in history)
        for ci,(baselines,models) in enumerate(zip(data['baseline_ttc_repeats'],data['model_ttc_repeats'])):
            for ri,b in enumerate(baselines):
                for ii,repeats in enumerate(b):
                    expected=(statistics.mean(repeats)/statistics.mean(models[ii])-1)*100
                    assert abs(expected-model['sp'][ci][ri][ii])<1e-7
        flat=lambda a:[v for c in a for r in c for v in r]
        sp=statistics.mean(flat(model['sp'])); bmean=statistics.mean(flat(data['baseline_ttc'])); xmean=statistics.mean(v for c in model['ttc'] for v in c)
        summary[family]=dict(mean_sp=sp,paper_mean_sp=paper[family],gap_pp=sp-paper[family],mean_baseline_ttc=bmean,mean_model_ttc=xmean)
        if family=='nominal':
            controls=[]
            for i in range(3):controls+=read(STAGE/f'comparison/shard_{i}/rows.json')['rows']
            sensitivity=[]
            for eligibility in ('full_pool','ready_priority','ready_wait'):
                selected=[r for r in controls if r['queue_mode']=='arrival_fcfs' and r['eligibility']==eligibility and r['method'].startswith('R')]
                assert len(selected)==600
                if eligibility=='full_pool':
                    for r in selected:
                        assert abs(r['ttc']-data['baseline_ttc'][r['case_index']][int(r['method'][1:])-1][r['seed']-20001])<1e-5
                ratios=[(r['ttc']/model['ttc'][r['case_index']][r['seed']-20001]-1)*100 for r in selected]
                sensitivity.append(dict(eligibility=eligibility,mean_sp=statistics.mean(ratios),
                    schedules=600,scope='same freshly trained v7 model; alternative baseline eligibility remains unconfirmed'))
            summary[family]['baseline_sensitivity']=sensitivity
        report.append(f'| {labels[family]} | {sp:.2f}% | {paper[family]:.2f}% | {sp-paper[family]:+.2f} | {bmean:,.2f} | {xmean:,.2f} |')
        count+=len(data['cases'])*len(data['test_seeds'])*data['repetitions']*11
    report+=['','先对同一实例的运输重复平均TTC，再逐实例计算SP，最后平均比值；每类仅一个训练种子。',
        '候选范围和FCFS的完整敏感性结果另见comparison_summary.json；没有按与论文SP的距离选择分支或检查点。']
    report+=['','## Table IV基线候选范围敏感性','',
        '以下沿用同一个v7模型和实际到达FCFS环境，只改变十个纯规则的候选范围。公开文本不能唯一确认作者采用哪种，因此三种都报告，不能选最接近的冒充作者口径。','',
        '| 基线候选范围 | 平均SP |','|---|---:|']
    for r in summary['nominal']['baseline_sensitivity']: report.append(f"| {r['eligibility']} | {r['mean_sp']:.2f}% |")
    (ROOT.parent/'output/参考代码对齐后的正式实验-2026-10-29.md').write_text('\n'.join(report)+'\n',encoding='utf8')
    (STAGE/'summary_v7.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    (STAGE/'validation_v7.json').write_text(json.dumps(dict(status='passed',training_episodes=8000,test_schedules=count),indent=2),encoding='utf8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
