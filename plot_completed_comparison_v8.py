"""Table V/Fig.8 outputs and honest outcome summary from completed tests."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
ROOT=Path(__file__).resolve().parent;S=ROOT/'experiments/v8_followup_20261102';OUT=ROOT.parent/'output'
FAMILIES=('nominal','breakdown','rework','transport')
LABELS=dict(nominal='New arrivals',breakdown='Breakdowns',rework='Reworks',transport='Fuzzy transport')
CHINESE=dict(nominal='新工件到达',breakdown='机器故障',rework='工件返工',transport='模糊运输')
NAMES=['GR1','GR2','GR3','GR4','Luo','Park','Li','Lei']
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))

def main():
    audit=read(S/'completion_audit_20261103.json');assert audit['status']=='passed'
    results={family:{method:read(S/'comparison_evaluation'/method/family/'results.json') for method in NAMES[4:]} for family in FAMILIES}
    gp={family:read(S/'gp'/family/'results.json') for family in FAMILIES}
    means={};sp={}
    for family in FAMILIES:
        original=read(S.parent/'paper_state_fix_20261030/results'/family/'results.json')
        x=np.asarray(original['models']['50']['ttc'])
        means[family]={method:results[family][method]['mean_ttc'] for method in NAMES[4:]};means[family]['Main']=float(x.mean())
        sp[family]={method:np.asarray(results[family][method]['sp']) for method in NAMES[4:]}
        for i,name in enumerate(NAMES[:4]):
            means[family][name]=gp[family]['mean_ttc'][i]
            sp[family][name]=np.asarray(gp[family]['sp'])[:,i,:]
    table=[]
    for ci,case in enumerate(gp['nominal']['cases']):
        row=dict(case=case,methods={})
        for name in NAMES:
            vals=sp['nominal'][name][ci]
            assert len(vals)==5
            row['methods'][name]=dict(mean=float(vals.mean()),std=float(vals.std(ddof=0)),sp=vals.tolist())
        table.append(row)
    (S/'table_v_completed_20261103.json').write_text(json.dumps(dict(status='complete',statistic='mean/std SP across five instances per cell; std ddof=0',rows=table),ensure_ascii=False,indent=2),encoding='utf8')
    lines=['# Table V 本地复现对照结果','', '单元格为5实例SP均值/标准差（%，ddof=0）。正值表示主方法更好，负值表示对比方法更好。公开GP表达式及DRL本地补充定义均已披露；每个方法/场景1个训练模型。',
        '', '| Jnew | DDTH | U | '+' | '.join(NAMES)+' |','|---:|---:|---:|'+'---:|'*8]
    for row in table:
        c=row['case'];lines.append(f'| {c["jnew"]} | {c["DDTH"]} | {c["U"]} | '+' | '.join(f'{row["methods"][n]["mean"]:.2f}/{row["methods"][n]["std"]:.2f}' for n in NAMES)+' |')
    (OUT/'TableV-v8-GP与DRL完整对照.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    order=['Main','Lei','Luo','Li','GR1','GR2','GR3','GR4','Park']
    fig,axs=plt.subplots(2,2,figsize=(12,9))
    for ax,family in zip(axs.flat,FAMILIES):
        vals=[means[family][n] for n in order]
        for i,(name,v) in enumerate(zip(order,vals)):
            color='#23649b' if name=='Main' else '#be572c' if name=='Lei' else '#8a96a5'
            ax.scatter(v,i,s=55 if name in ('Main','Lei') else 28,color=color,zorder=3)
            ax.annotate(f'{v:,.0f}',(v,i),xytext=(6,0),textcoords='offset points',va='center',fontsize=8)
        ax.set_yticks(range(len(order)),order);ax.invert_yaxis();ax.set_xscale('log');ax.set_xlim(11000,1400000)
        ax.set(title=LABELS[family],xlabel='Mean TTC (log scale; lower is better)');ax.grid(axis='x',alpha=.2)
    fig.suptitle('Completed v8 comparison: published GP expressions and local DRL adaptations',fontsize=12)
    fig.tight_layout(rect=[0,0,1,.96])
    for ext in ('png','svg'):fig.savefig(OUT/f'v8-comparison-mean-TTC.{ext}',dpi=180)
    plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(15,4.8))
    for ax,family in zip(axs,('breakdown','rework','transport')):
        vals=[sp[family][n].ravel() for n in NAMES]
        boxes=ax.boxplot(vals,patch_artist=True,showfliers=True)
        for name,patch in zip(NAMES,boxes['boxes']):
            patch.set_facecolor('#edb69d' if name=='Lei' else '#bdd1e1' if name in NAMES[4:] else '#d6dbe1')
        ax.axhline(0,color='#172334',lw=1,ls='--');ax.set_yscale('symlog',linthresh=50)
        all_values=np.concatenate(vals);ax.set_ylim(min(-70,float(all_values.min())-10),float(all_values.max())*1.25+20)
        ax.set_xticks(range(1,9),NAMES,rotation=35,ha='right')
        ax.set(title=LABELS[family],ylabel='SP (%) — symlog outside ±50%');ax.grid(axis='y',alpha=.2)
        lo,hi=ax.get_ylim();ticks=[v for v in (-100,-50,0,50,100,500,1000,5000,10000,50000) if lo<=v<=hi]
        ax.set_yticks(ticks);ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:,.0f}'))
    fig.suptitle('Fig.8-style distributions: SP < 0 means comparator beats Main',fontsize=12)
    fig.tight_layout(rect=[0,0,1,.94])
    for ext in ('png','svg'):fig.savefig(OUT/f'Fig8-v8-GP-DRL-comparison.{ext}',dpi=180)
    plt.close(fig)
    summary=['# v8 四类DRL完成核实与结果','', '核实日期：2026-11-03。16个模型均完成2000回合，共32000回合；1320个正式测试排程全部完成，队列无失败重试。',
        '', '最重要的结果：当前主方法优于Luo、Park、Li及公开GP表达式，但Lei在四类场景的平均TTC均优于当前主方法。该负结果原样保留，不能表述为主方法全面领先。',
        '', '| 场景 | 当前主方法平均TTC | Lei平均TTC | Lei相对主方法TTC变化 | Lei胜出实例 |', '|---|---:|---:|---:|---:|']
    for family in FAMILIES:
        row=next(r for r in audit['rows'] if r['method']=='Lei' and r['family']==family)
        summary.append(f'| {CHINESE[family]} | {row["mean_main"]:.2f} | {row["mean_comparator"]:.2f} | {row["change_vs_main_pct"]:+.2f}% | {row["comparator_wins"]}/{row["instances"]} |')
    summary += ['', 'TTC变化按“平均TTC之比”计算，不能与“逐实例SP的均值”混用。模糊运输先对每实例5次重复取TTC均值，再进行实例比较。',
        '', '已核实32000条训练记录、每100回合的固定验证、16个检查点依据验证最小值选取、全部测试实例/重复维度、SP重算和评测期间归一化冻结；当前检查点哈希与实际评估模型一致。',
        '', '## 结论边界', '', '每方法每场景目前只有一个训练种子，不能据此宣称多种子稳定优越。Park结果较弱，也不能直接当作原作者方法性能。',
        'Lei的暂存/批量释放时点、31维critic输入、共享候选编码和固定SCTA等属于已同意并记录的本地补充定义；其收益可能来自高层释放、端到端选择或两者交互，当前结果没有将这些贡献分开。',
        'GP是作者公开表达式在已披露终端编码下的重放，不计为重新执行作者GP进化训练。',
        '', '## 后续优先顺序', '', '先在同一实例与检查点下拆分Lei的高层暂存/释放和端到端选择贡献，并核查Park的验证轨迹及proto-action选择分布；不要为了让主方法领先而改测试集、筛掉Lei或增加选择性训练。确认机制后，再决定统一补做多种子。',
        '', '图表：v8-comparison-mean-TTC.png、Fig8-v8-GP-DRL-comparison.png；Table V逐工况均值/标准差见TableV-v8-GP与DRL完整对照.md。']
    replay=[]
    for method in ('main','Lei'):
        p=S/f'completion_replay_{method}_20261103.json'
        if p.exists():
            r=read(p);assert r['status']=='passed';replay.extend(r['rows'])
    if len(replay)==8:summary += ['', '额外重放：主方法与Lei在四类场景各预先取第一实例，共8个排程，全部实际送达成品区、Lei暂存集合清空；独立逐工件TTC与原保存值一致。该抽查不是对所有测试路径的穷尽证明。']
    (OUT/'v8对比实验完成核实-2026-11-03.md').write_text('\n'.join(summary)+'\n',encoding='utf8')
    print('Completed Table V, Fig.8-style distributions, TTC comparison and verified outcome report')

if __name__=='__main__':main()
