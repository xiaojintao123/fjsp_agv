"""Validate completed v5 results and compare with supplied supplementary tables."""
from pathlib import Path
from zipfile import ZipFile
import hashlib,json,statistics
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parent;STAGE=ROOT/'experiments/paper_definition_audit_20261028'
SOURCE=STAGE/'source_v5';OUT=ROOT.parent/'output'

def read(p):return json.loads(p.read_text(encoding='utf8'))

def main():
    manifest=read(STAGE/'source_v5_hashes.json')
    assert all(hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()==expected for name,expected in manifest.items())
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    with ZipFile(r'C:/Users/15971/Desktop/supp1-3520381.docx') as z:doc=ET.fromstring(z.read('word/document.xml'))
    t=doc.findall('.//w:tbl',ns)[3]
    rows=[[''.join(v.text or '' for v in c.findall('.//w:t',ns)) for c in r.findall('w:tc',ns)] for r in t.findall('w:tr',ns)]
    paper={}
    t_nom=doc.findall('.//w:tbl',ns)[2]
    nominal_rows=[[''.join(v.text or '' for v in c.findall('.//w:t',ns)) for c in r.findall('w:tc',ns)] for r in t_nom.findall('w:tr',ns)]
    paper['nominal']=[[float(v.split('/')[0]) for v in r[3:]] for r in nominal_rows[1:]]
    assert len(paper['nominal'])==12 and all(len(r)==10 for r in paper['nominal'])
    for family,rr in [('breakdown',rows[2:8]),('rework',rows[9:15]),('transport',rows[16:19])]:
        paper[family]=[[float(v.split('/')[0]) for v in r[3:]] for r in rr]
        assert all(len(r)==10 for r in paper[family])
    metrics={};baseline_count=model_count=0
    report=['# 论文定义复核后的新实验结果','',
        'v5 为单独冻结的新源码、从头训练的新模型。每类一个 seed 50，2000 回合；旧 v2/v3/v4 数据保留。定义及未决解释见《论文方法逐项对齐说明-2026-10-28.md》。','',
        '| 实验 | 当前平均 SP | 论文平均 SP | 差距（百分点） |','|---|---:|---:|---:|']
    for family in ('nominal','breakdown','rework','transport'):
        folder=STAGE/'results'/family;d=read(folder/'results.json');m=d['models']['50']
        cal=read(folder/'seed_50/best/caliber.json');assert cal['SOURCE_HASH']==d['source_hash'] and cal['METHOD_VERSION']==5
        assert d['all_completed'] and len(d['cases'])==(12 if family=='nominal' else 3 if family=='transport' else 6)
        hist=[json.loads(s) for s in (folder/'seed_50/history.jsonl').read_text().splitlines()]
        assert len(hist)==2000 and all(r['done'] for r in hist)
        for a,b in zip(hist,hist[1:]):
            assert (b['problem']['index']==a['problem']['index']+1) if a['updated'] else (b['problem']==a['problem'])
        for ci,(baselines,x) in enumerate(zip(d['baseline_ttc_repeats'],d['model_ttc_repeats'])):
            xm=[statistics.mean(v) for v in x]
            for ri,br in enumerate(baselines):
                for ii,v in enumerate(br):
                    y=statistics.mean(v);expected=(y-xm[ii])/xm[ii]*100
                    assert abs(expected-m['sp'][ci][ri][ii])<1e-8
        mean=statistics.mean(v for c in m['sp'] for r in c for v in r)
        pm=statistics.mean(v for c in paper[family] for v in c) if family in paper else None
        metrics[family]=dict(mean_sp=mean,paper_mean_sp=pm,gap_pp=(mean-pm if pm is not None else None))
        report.append(f'| {family} | {mean:.2f}% | '+(f'{pm:.2f}% | {mean-pm:+.2f} |' if pm is not None else '见原始 Table IV 对照 | — |'))
        n=len(d['cases'])*len(d['test_seeds'])*d['repetitions'];model_count+=n;baseline_count+=n*10
    report+=['',f'共 {baseline_count} 次规则排程和 {model_count} 次模型排程，全部完工。运输场景每实例五次，先平均 TTC 再算 SP。',
        '论文的平均 SP 由 Table S-Ⅳ 对应单元格等权汇总，非同一批实例的配对比较。高 SP 不能单独证明优于论文；不选择最接近论文数值的实现或种子。',
        '本轮每类只有一个训练种子，原始实例与作者原始代码尚未取得，不能证明数值完全复现。',
        '',f'数据：{STAGE / "results"}','']
    (OUT/'论文定义复核后实验结果-2026-10-28.md').write_text('\n'.join(report),encoding='utf8')
    (STAGE/'summary_v5.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf8')
    (STAGE/'validation_v5.json').write_text(json.dumps(dict(status='passed',training_episodes=8000,
        baseline_schedules=baseline_count,model_schedules=model_count),indent=2),encoding='utf8')
    print(json.dumps(metrics,ensure_ascii=False))

if __name__=='__main__':main()
