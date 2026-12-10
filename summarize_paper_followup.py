"""Export reproducible follow-up experiment tables and figures."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'_pylib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
STAGE=ROOT/'experiments/paper_followup_20261028'
OUT=ROOT.parent/'output';OUT.mkdir(exist_ok=True)
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))

def draw_boxes(ax,values,cases,title):
    colors=plt.cm.tab10(np.linspace(0,.7,len(cases)))
    for ci,c in enumerate(cases):
        positions=np.arange(10)*(len(cases)+1)+ci
        box=ax.boxplot([values[ci,ri,:] for ri in range(10)],positions=positions,widths=.7,
                       patch_artist=True,showfliers=True)
        for patch in box['boxes']:patch.set_facecolor(colors[ci]);patch.set_alpha(.7)
        label='/'.join(f'{k}={v}' for k,v in c.items());ax.plot([],[],color=colors[ci],lw=5,label=label)
    ax.set_xticks(np.arange(10)*(len(cases)+1)+(len(cases)-1)/2,[f'R{i}' for i in range(1,11)])
    ax.axhline(0,color='gray',lw=.7);ax.set(ylabel='SP (%)',title=title)
    ax.legend(ncol=3,fontsize=8,loc='upper right')

def main():
    rows=[];metrics={};seeds=list(range(50,55))
    repeat_path=STAGE/'fig7c_repeat5/fig7_results.json'
    repeated=repeat_path.exists()
    if repeated:
        assert read(STAGE/'fig7c_repeat5/status.json')['status']=='complete'
        assert read(STAGE/'fig7c_repeat5/validation.json')['status']=='passed'
        assert read(repeat_path)['repetitions_per_instance']==5
    for name in ('Sigmoid','TS','MS','AS'):
        values=[]
        for seed in seeds:
            d=read(STAGE/f'table_iii_seed_{seed}.json')['results']
            for x,y in zip(d['X'],d[name]):
                if not (x['done'] and y['done']):raise RuntimeError('Incomplete decoder condition')
                values.append((y['ttc']-x['ttc'])/x['ttc']*100)
        metrics[name]=dict(mean=float(np.mean(values)),std=float(np.std(values,ddof=1)),
                           positive_pairs=int(np.sum(np.array(values)>0)),pairs=len(values))
        rows.append(f'| {name} | {np.mean(values):.2f}% | {np.std(values,ddof=1):.2f} | {np.sum(np.array(values)>0)}/100 |')
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    bars=ax.bar(list(metrics),[d['mean'] for d in metrics.values()],color='#29798c')
    ax.bar_label(bars,fmt='%.2f%%');ax.axhline(0,color='black',lw=.7)
    ax.set(ylabel='Mean SP (%)',title='Decoder ablation: 5 models × 20 cases')
    fig.savefig(OUT/'TableIII-修复后消融-2026-10-28.png',dpi=180);plt.close(fig)
    report=['# 论文后续实验结果','',
            ('> Fig.7(c) 已补齐每实例五次运输波动重复评估，先平均 TTC 再计算 SP；原单次数据另行保留。' if repeated else
             '> 复核更正：当前 Fig.7(c) 为每实例单次评估。正文要求同一实例每个方法运行 5 次并以平均 TTC 比较，此步骤尚待补齐；现有完工和源码校验不等同于完成该重复评估。'),'',
            '## 动作解码消融（Table III）','',
            '沿用上一轮冻结的 v2 仿真与五个最优模型。20 个新实例 × 5 个模型 × 5 个条件，共 500 次排程，全部完工。',
            '完整方法为 X，去掉相应组件的方法为 Y，SP=(TTC_Y−TTC_X)/TTC_X×100%。正值表示去掉组件后变差。',
            '', '| 去掉的组件 | 平均 SP | 配对 SP 标准差 | SP>0 配对数 |','|---|---:|---:|---:|']+rows
    reward=[];raw={}
    for seed in seeds:
        d=read(STAGE/f'reward_eval_seed_{seed}.json');reward.append(d['sp']);raw[str(seed)]=d
    reward=np.array(reward);case_mean=reward.mean(axis=0)
    metrics['reward']=dict(mean=float(reward.mean()),seed_means=reward.mean(axis=1).tolist(),
        seed_std=float(reward.mean(axis=1).std(ddof=1)),positive_case_means=int((case_mean>0).sum()),cases=30)
    fig,ax=plt.subplots(figsize=(12,4),layout='constrained')
    ax.bar(range(1,31),case_mean,color=np.where(case_mean>=0,'#29798c','#d17049'))
    ax.axhline(0,color='black',lw=.7);ax.set(xlabel='Test instance',ylabel='Seed-averaged SP (%)',title='Reward ablation: alpha=10 vs alpha=0')
    fig.savefig(OUT/'Fig6-奖励消融-2026-10-28.png',dpi=180);plt.close(fig)
    report+=['','## 奖励消融（Fig.6 对应实验）','',
        'α=10 使用上一轮五组 600 回合的最优模型；α=0 采用相同冻结源码、种子、训练实例、预算及选点协议从头训练。',
        '在同一批 30 个新实例上评价，合计 300 次排程。SP=(TTC_α0−TTC_α10)/TTC_α10×100%。',
        f'平均 SP={reward.mean():.2f}%；种子均值间标准差={reward.mean(axis=1).std(ddof=1):.2f} 个百分点。',
        f'先在每个实例上对五个种子取平均，30 个实例中有 {(case_mean>0).sum()} 个 SP>0。',
        '', '| 种子 | 平均 SP | α=10 平均 TTC | α=0 平均 TTC |','|---|---:|---:|---:|']
    for i,seed in enumerate(seeds):
        d=raw[str(seed)]['results'];report.append(f'| {seed} | {reward[i].mean():.2f}% | {np.mean(d["10"]):.2f} | {np.mean(d["0"]):.2f} |')
    fig,axes=plt.subplots(3,1,figsize=(16,12),layout='constrained')
    for ax,family in zip(axes,('breakdown','rework','transport')):
        version='fig7_v3' if family=='transport' else 'fig7_v4'
        d=read(repeat_path if family=='transport' and repeated else STAGE/f'{version}/{family}/fig7_results.json')
        if not d['all_completed']:raise RuntimeError('Incomplete disturbance evaluation')
        stack=np.array([m['sp'] for m in d['models'].values()]);averaged=stack.mean(axis=0)
        metrics[family]=dict(mean=float(stack.mean()),seed_means=stack.mean(axis=(1,2,3)).tolist(),
            seed_std=(float(stack.mean(axis=(1,2,3)).std(ddof=1)) if len(stack)>1 else None),cases=d['cases'],
            repetitions_per_instance=(5 if family=='transport' and repeated else 1))
        title=family+(' (5 transport repeats per fixed instance)' if family=='transport' and repeated else '')
        draw_boxes(ax,averaged,d['cases'],title)
        section=['',f'## Fig.7：{family}','',
            f'{len(stack)} 个训练种子，每个 600 回合。平均 SP={stack.mean():.2f}%；本轮未开展跨种子稳定性验证。',
            'SP=(TTC_规则−TTC_模型)/TTC_模型×100%；以下各格为十个测试实例的 SP 均值/样本标准差，单位为 % / 百分点。',
            '', '| 参数 | '+ ' | '.join(f'R{i}' for i in range(1,11))+' |',
            '|---|'+'---:|'*10]
        for c,v in zip(d['cases'],averaged):
            label=', '.join(f'{k}={x}' for k,x in c.items())
            section.append('| '+label+' | '+' | '.join(f'{x.mean():.2f}/{x.std(ddof=1):.2f}' for x in v)+' |')
        if family=='transport' and repeated:
            old=d['previous_single_run_mean_sp'];new=float(stack.mean())
            metrics[family]['previous_single_run_mean_sp']=old
            metrics[family]['change_percentage_points']=new-old
            details=['','每个方法在每个固定实例上运行 5 次，只改变运输波动随机种子。先对五个 TTC 分别求均值，再计算 SP；不直接平均五个 SP。',
                '原来的 30 个实例不变，十条规则共 1500 次、模型 150 次排程，全部完工。每个规则/参数组的箱线图仍为十个实例的 SP，未把五次重复当作五十个独立实例。',
                f'旧单次评估平均 SP={old:.2f}%，本次五次平均评估为 {new:.2f}%，变化 {new-old:+.2f} 个百分点。',
                '全部 330 个原单次 TTC 均由本次第零次重复重现；各方法及重复的工件/到达指纹一致。模型文件哈希保持不变，未重新训练。',
                '相同五个运输种子用于所有方法；这是可重放的实验选择，并不表示不同策略的每条物理运输路径受到完全相同的波动。',
                f'原始逐次数据和协议：{STAGE / "fig7c_repeat5"}','']
            section+=details
            (OUT/'Fig7c-模糊运输主实验-2026-10-28.md').write_text('\n'.join(['# Fig.7c 五次重复评估','']+section[3:]),encoding='utf8')
            figc,axc=plt.subplots(figsize=(13,4.5),layout='constrained')
            draw_boxes(axc,averaged,d['cases'],'Fuzzy transportation: seed 50, 5 repeats per fixed instance')
            figc.savefig(OUT/'Fig7c-模糊运输主实验-2026-10-28.png',dpi=180);plt.close(figc)
        report+=section
    fig.savefig(OUT/'Fig7-专项扰动比较-2026-10-28.png',dpi=180);plt.close(fig)
    report+=['','## 方法与解释边界','',
        '故障时撤销受影响工序及其提前分配，回任务池重选机器与 AGV；修复时对同类机器输入缓冲任务重排；返工任务也回池重选。载货配送不取消，取消空驶指派时先走完已开始的取料行程。',
        ('Fig.7 包括 15 个参数组、每组 10 个测试实例。(a)(b) 沿用已完成评估；(c) 每实例重复五次。当前汇总共含十条规则 2700 次、单种子模型 270 次有效排程。每格仍按十个实例的 SP 统计均值/样本标准差。' if repeated else
         'Fig.7 包括 15 个参数组、每组 10 个测试实例，十条基线共 1500 次排程，单种子模型共 150 次排程，全部完工。图和表中每个模型对十个实例计算 SP，再统计均值/样本标准差。'),
        '训练、选点与测试实例分离；源码及配置已冻结。所有数据保留，未通过剔除不利实例来提高 SP。',
        '故障、返工使用 v4：修正取消空驶任务后利用率重复扣减的观测错误，并从头重新训练。模糊运输没有任务取消，保留已完成的 v3 模型；五次评估使用冻结 v3 和只改独立运输随机种子的评估适配层。旧版故障、返工未完成训练不计入主实验。22 项原有正确性检查通过；重复评估另行验证实例不变、随机性可重放、原成本重现及先平均 TTC 的汇总顺序。',
        'Table III 使用五个模型，论文该表使用十个模型；训练预算固定为 600 回合，不自动证明充分收敛。TLT=110.5 秒、噪声标准差=1、GAE lambda=0.95 及 S/RT 的解释仍是需与作者原始实现核对的细节。',
        '不可用候选的归一化边界等实现细节也尚未取得作者原始代码验证。均值方向不能替代统计显著性检验，也不能仅凭高 SP 宣称完整复现成功。',
        '论文来源：[IEEE 论文页面](https://ieeexplore.ieee.org/document/10829984)，并结合用户提供的论文 PDF 和补充材料。',
        '',f'原始数据目录：{STAGE}','']
    (OUT/'论文后续实验结果-2026-10-28.md').write_text('\n'.join(report),encoding='utf8')
    (STAGE/'summary.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(metrics,ensure_ascii=False))

if __name__=='__main__':main()
