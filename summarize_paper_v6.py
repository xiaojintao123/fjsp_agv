"""Validate and export formal v6 results without modifying historical runs."""
from pathlib import Path
import hashlib,json,statistics
from zipfile import ZipFile
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parent;STAGE=ROOT/'experiments/paper_execution_fix_20261029'

def read(p):return json.loads(p.read_text(encoding='utf8'))
def main():
    manifest=read(STAGE/'source_v6_hashes.json')
    assert all(hashlib.sha256((STAGE/'source_v6'/k).read_bytes()).hexdigest()==v for k,v in manifest.items())
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    with ZipFile('C:/Users/15971/Desktop/supp1-3520381.docx') as z:doc=ET.fromstring(z.read('word/document.xml'))
    tables=doc.findall('.//w:tbl',ns)
    def table(i):return [[''.join(t.text or '' for t in c.findall('.//w:t',ns)) for c in r.findall('w:tc',ns)] for r in tables[i].findall('w:tr',ns)]
    nominal=table(2)[1:];dist=table(3)
    paper={f:statistics.mean(float(v.split('/')[0]) for r in rr for v in r[3:]) for f,rr in [('nominal',nominal),('breakdown',dist[2:8]),('rework',dist[9:15]),('transport',dist[16:19])]}
    summary={};count=0;report=['# 修正车辆执行后的 v6 正式实验','',
      '每类从头训练一个seed 50模型，各2000回合；固定验证集选最佳模型，测试集不参与选模。定义及明确假设见冻结源码paper_v6_definitions.json。旧v5模型迁移对照与本表分开。','',
      '| 实验 | 平均SP | 论文平均SP | 差距（百分点） | 规则平均TTC | 模型平均TTC |','|---|---:|---:|---:|---:|---:|']
    labels=dict(nominal='新工件到达',transport='模糊运输',breakdown='机器故障',rework='工件返工')
    for family in ['nominal','transport','breakdown','rework']:
        folder=STAGE/'results'/family;data=read(folder/'results.json');m=data['models']['50'];cal=read(folder/'seed_50/best/caliber.json')
        assert data['all_completed'] and cal['METHOD_VERSION']==6 and data['source_hash']==cal['SOURCE_HASH']
        history=[json.loads(x) for x in (folder/'seed_50/history.jsonl').read_text(encoding='utf8').splitlines()]
        assert len(history)==2000 and all(x['done'] for x in history)
        for ci,(b,x) in enumerate(zip(data['baseline_ttc_repeats'],data['model_ttc_repeats'])):
            for ri,bb in enumerate(b):
                for ii,vs in enumerate(bb):
                    expected=(statistics.mean(vs)/statistics.mean(x[ii])-1)*100
                    assert abs(expected-m['sp'][ci][ri][ii])<1e-7
        flat=lambda a:[v for c in a for r in c for v in r]
        sp=statistics.mean(flat(m['sp']));bmean=statistics.mean(flat(data['baseline_ttc']));xmean=statistics.mean(v for c in m['ttc'] for v in c)
        summary[family]=dict(mean_sp=sp,paper_mean_sp=paper[family],gap_pp=sp-paper[family],mean_baseline_ttc=bmean,mean_model_ttc=xmean)
        report.append(f'| {labels[family]} | {sp:.2f}% | {paper[family]:.2f}% | {sp-paper[family]:+.2f} | {bmean:,.2f} | {xmean:,.2f} |')
        count+=len(data['cases'])*len(data['test_seeds'])*data['repetitions']*11
    report+=['','SP=(规则TTC−模型TTC)/模型TTC×100%，先平均同实例重复再计算比值。论文均值来自对应补充表；作者实例与代码未公开给本项目，不能据此证明完全数值复现。',
      '',f'所有 {count} 次测试排程均完工。每类只有一个训练种子，不能估计训练种子间方差。']
    (ROOT.parent/'output/修正车辆执行后的正式实验-2026-10-29.md').write_text('\n'.join(report)+'\n',encoding='utf8')
    (STAGE/'summary_v6.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    (STAGE/'validation_v6.json').write_text(json.dumps(dict(status='passed',training_episodes=8000,test_schedules=count),indent=2),encoding='utf8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
