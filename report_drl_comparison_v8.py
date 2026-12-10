"""Update a partial or final comparison report using completed tests only."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent;S=ROOT/'experiments/v8_followup_20261102'
def read(p):
    try:return json.loads(Path(p).read_text(encoding='utf8'))
    except (ValueError,OSError):return {}

def main():
    rows=[];lines=['# v8 GP与四类DRL对比进度和结果','',
        '按论文公开结构实现；未披露的定义和训练参数采用已记录的本地选择。不是作者原代码或作者精确配置。每方法每类场景1个seed=50模型、2000回合，验证选点，测试不参与选点。',
        '', 'GP为补充材料公开表达式重放，沿用已披露的终端编码；不计作重新执行作者GP进化训练。',
        '', '| 方法 | 场景 | 训练回合 | 最佳验证回合 | 测试状态 | 平均TTC | 主方法相对该方法mean SP |',
        '|---|---|---:|---:|---|---:|---:|']
    for method in ('Luo','Park','Li','Lei'):
        for family in ('nominal','breakdown','rework','transport'):
            p=read(S/'comparison'/method/family/'seed_50/progress.json')
            r=read(S/'comparison_evaluation'/method/family/'results.json')
            done=r.get('status')=='complete' and not r.get('preflight',True)
            row=dict(method=method,family=family,training_episode=p.get('episode',0),best_episode=p.get('best_episode'),test_complete=done)
            if done:row.update(mean_ttc=r['mean_ttc'],mean_sp=r['mean_sp'],schedules=r['complete_schedules'])
            rows.append(row)
            lines.append(f'| {method} | {family} | {row["training_episode"]}/2000 | {row["best_episode"] or "—"} | '+
                (f'完成 | {r["mean_ttc"]:.2f} | {r["mean_sp"]:.2f}% |' if done else '未完成 | — | — |'))
    complete=sum(r['test_complete'] for r in rows);schedules=sum(r.get('schedules',0) for r in rows)
    lines+=['',f'四类DRL已完成正式评测：{complete}/16个方法-场景模型，共{schedules}/1320个测试排程。未完成项不填入预检、训练或验证成绩。',
        '', 'SP=(TTC对比方法−TTC主方法)/TTC主方法×100%，逐实例计算后聚合；正值表示主方法更好。模糊运输先对每实例5次TTC取均值。',
        '', '## 公开GP表达式对照', '', '| 场景 | GR1 TTC | GR2 TTC | GR3 TTC | GR4 TTC | 排程 |','|---|---:|---:|---:|---:|---:|']
    for family in ('nominal','breakdown','rework','transport'):
        gp=read(S/'gp'/family/'results.json')
        if gp:lines.append('|'+family+'|'+'|'.join(f'{v:.2f}' for v in gp['mean_ttc'])+f'|{gp["schedules"]}|')
    lines+=['', '## 具体本地定义', '',
        'Luo：六条任务规则BEWT/LWKR/CR/EDD/SRT/SPT、三条机器规则SURM/SDPT/SCTM，离散规则选择；AGV固定SCPT；MAPPO训练。',
        'Park：三个DDPG actor，proto-action维度6/3/3；候选向量为归一化任务/机器/AGV属性，欧氏距离最近邻解码；集中critic，回放与软目标更新。',
        'Li：四条公开GP表达式作为HDQN动作；Double Q、优先经验回放、软目标更新；机器SCTM、AGV SCTA。',
        'Lei：MAPPO高层暂存/批量释放新到达工件，三个低层决策角色；任务和机器由共享候选编码网络直接选择，AGV固定SCTA。只有暂存工件且没有已释放未完工任务时强制释放，避免空闲故障事件无限推进。',
        '', 'Park/Li固定回放容量100000、batch512、warmup6400、每4个决策更新、γ=.99、τ=.005、奖励除以1000；网络128-64-64。Park actor lr=1e-4/critic lr=1e-3、噪声std=.1；Li lr=1e-4、PER α=.6/β=.4→1、ε=1→.05。',
        'Luo/Lei采用主方法MAPPO预算和学习率日程、MUC6400/batch512/8次复用。Lei categorical温度为1，critic增加暂存信息。详细配置随检查点与源码指纹保存。']
    target=ROOT.parent/'output/GP与四类DRL-v8运行结果.md'
    target.write_text('\n'.join(lines)+'\n',encoding='utf8')
    summary=dict(status='complete' if complete==16 else 'partial',complete_models=complete,complete_schedules=schedules,rows=rows)
    p=S/'comparison_summary.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8');tmp.replace(p)
    print(f'Comparison report: {complete}/16 models, {schedules}/1320 schedules',flush=True)

if __name__=='__main__':main()
