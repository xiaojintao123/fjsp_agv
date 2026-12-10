"""Locked-checkpoint evaluation and paired full-budget reporting."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import random
import statistics as st

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/fault_full_budget_20261105'
REPORT=ROOT.parent/'output/故障完整预算A-B配对结果-v14-2026-11-05.md'


def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def evaluate(arm,seed,label):
    import fault_full_budget_v14 as w
    w.verify();lock=read(STAGE/'evaluation_lock.json')['models'][f'{arm}/{seed}/{label}']
    path=Path(lock['model_path']);assert sha(path/'checkpoint_manifest.json')==lock['manifest_sha256']
    folder=STAGE/'evaluation'/label/arm/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
    if label=='final':
        other=read(STAGE/'evaluation_lock.json')['models'][f'{arm}/{seed}/selected']
        if other['model_path']==lock['model_path']:
            source=STAGE/'evaluation/selected'/arm/f'seed_{seed}/results.json'
            if source.exists():
                result=read(source);assert result['checkpoint']==lock
                w.atomic(folder/'results.json',dict(result,label=label,evaluation_reused=True,reused_from=str(source)))
                w.atomic(folder/'progress.json',dict(status='complete',completed=120,total=120,reused=True));return
    agents=w.load_model(path,arm);plan=read(STAGE/'plan.json');rows=[]
    protocol=dict(arm=arm,seed=seed,label=label,checkpoint=lock,seeds=plan['evaluation_seeds'],cases=plan['cases'],
        plan_sha256=sha(STAGE/'plan.json'))
    if (folder/'protocol.json').exists():assert read(folder/'protocol.json')==protocol
    else:w.atomic(folder/'protocol.json',protocol)
    for index,case in enumerate(plan['cases']):
        for instance_seed in plan['evaluation_seeds']:
            target=folder/f'case_{index}_seed_{instance_seed}.json'
            if target.exists():row=read(target)
            else:
                result=w.checked_episode(agents,case,instance_seed)
                info=result[-1]
                row=dict(case_index=index,case=case,instance_seed=instance_seed,ttc=result[0],
                    **{k:info[k] for k in ('done','independent_ttc','original_instance_preserved','workload_fingerprint')})
                w.atomic(target,row)
            assert row['done'] and abs(row['ttc']-row['independent_ttc'])<=1e-7
            rows.append(row);w.atomic(folder/'progress.json',dict(status='running',completed=len(rows),total=120))
            print(f'{arm} {seed} {label} evaluation {len(rows)}/120',flush=True)
    w.verify();w.atomic(folder/'results.json',dict(status='complete',arm=arm,seed=seed,label=label,
        checkpoint=lock,mean_ttc=st.mean(r['ttc'] for r in rows),rows=rows,evaluation_reused=False))
    w.atomic(folder/'progress.json',dict(status='complete',completed=120,total=120))


def main_report():
    plan=read(STAGE/'plan.json');assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    summary={}
    for label in ('selected','final'):
        data={arm:{seed:read(STAGE/'evaluation'/label/arm/f'seed_{seed}/results.json') for seed in plan['training_seeds']}
              for arm in ('A','B')}
        pairs=[]
        for seed in plan['training_seeds']:
            a={(r['case_index'],r['instance_seed']):r for r in data['A'][seed]['rows']}
            b={(r['case_index'],r['instance_seed']):r for r in data['B'][seed]['rows']}
            assert a.keys()==b.keys() and len(a)==120
            for key in a:
                assert a[key]['workload_fingerprint']==b[key]['workload_fingerprint']
                pairs.append(dict(training_seed=seed,case_index=key[0],instance_seed=key[1],A=a[key]['ttc'],B=b[key]['ttc']))
        means={arm:st.mean(result['mean_ttc'] for result in models.values()) for arm,models in data.items()}
        per_seed={str(seed):dict(A=data['A'][seed]['mean_ttc'],B=data['B'][seed]['mean_ttc'],
            change_pct=(data['B'][seed]['mean_ttc']/data['A'][seed]['mean_ttc']-1)*100) for seed in plan['training_seeds']}
        blocks={arm:[[sum(r[arm] for r in pairs if r['training_seed']==s and r['instance_seed']==i)
                        for i in plan['evaluation_seeds']] for s in plan['training_seeds']] for arm in ('A','B')}
        rng=random.Random(2026110514);draws=[]
        for _ in range(20000):
            ms=[rng.randrange(3) for _ in range(3)];ins=[rng.randrange(20) for _ in range(20)]
            totals={arm:sum(blocks[arm][m][i] for m in ms for i in ins) for arm in blocks}
            draws.append((totals['B']/totals['A']-1)*100)
        draws.sort();interval=[draws[int(.025*len(draws))],draws[int(.975*len(draws))]]
        per_case=[]
        for ci in range(6):
            subset=[r for r in pairs if r['case_index']==ci]
            a=st.mean(r['A'] for r in subset);b=st.mean(r['B'] for r in subset)
            per_case.append(dict(case=plan['cases'][ci],A=a,B=b,change_pct=(b/a-1)*100,
                paired_win_rate=sum(r['B']<r['A']-1e-7 for r in subset)/len(subset)))
        undefined_sp=sum(r['B']==0 for r in pairs)
        summary[label]=dict(means=means,change_pct=(means['B']/means['A']-1)*100,
            sp_of_mean_ttc_pct=(means['A']-means['B'])/means['B']*100 if means['B'] else None,
            mean_paired_paper_sp_pct=st.mean((r['A']-r['B'])/r['B']*100 for r in pairs) if not undefined_sp else None,
            undefined_paired_sp_count=undefined_sp,per_seed=per_seed,
            wins=sum(r['B']<r['A']-1e-7 for r in pairs),losses=sum(r['B']>r['A']+1e-7 for r in pairs),
            ties=sum(abs(r['B']-r['A'])<=1e-7 for r in pairs),per_case=per_case,paired_instances=len(pairs),
            paired_win_rate=sum(r['B']<r['A']-1e-7 for r in pairs)/len(pairs),
            exploratory_95pct_change_interval=interval,
            uncertainty_method='crossed paired bootstrap of 3 training seeds and 20 common instance-seed clusters; six cases fixed')
    result=dict(status='complete',models=6,training_episodes=12000,results=summary,
        source_and_plan_sha256=sha(STAGE/'plan.json'),all_seeds_reported=True,
        original_final_test_99001_99020_used=False,scope='full-budget fault A/B comparison, not the entire four-family paper suite')
    (STAGE/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    lines=['# 故障完整预算A/B配对结果（v14）','',
        'A为冻结的仅并列处理版本，B仅增加有效机器动作更新RMS。两版本均从新种子84/85/86重新训练2000回合，总6模型、12000回合；不按效果删除种子或提前停止。','',
        '主报告采用预先登记1500–2000回合内固定验证最优检查点；区间是本地后期定义。另报告第2000回合模型；全程最优点仅作训练曲线信息。全部模型和检查点在69000–69019新实例评估前锁定。','',
        '|报告口径|A平均TTC|B平均TTC|B相对A变化|配对胜/负/平|胜率|探索性95%区间|','|---|---:|---:|---:|---:|---:|---|']
    for label,value in summary.items():
        lo,hi=value['exploratory_95pct_change_interval']
        lines.append(f'|{label}|{value["means"]["A"]:.2f}|{value["means"]["B"]:.2f}|{value["change_pct"]:+.2f}%|{value["wins"]}/{value["losses"]}/{value["ties"]}|{value["paired_win_rate"]:.1%}|[{lo:+.2f}%, {hi:+.2f}%]|')
    lines+=['','负值表示B降低TTC。论文逐实例SP按(TTC_A−TTC_B)/TTC_B计算后求均值；均值TTC计算的SP另列，两者不混用。零分母会明确标记未定义，不静默剔除。只有3个训练seed，不把360个配对结果当成360次独立训练。','']
    for label,value in summary.items():
        lines += [f'## {label}：各训练seed','', '|seed|A TTC|B TTC|变化|','|---|---:|---:|---:|']
        for seed,v in value['per_seed'].items():lines.append(f'|{seed}|{v["A"]:.2f}|{v["B"]:.2f}|{v["change_pct"]:+.2f}%|')
        lines += ['', '|工况|A TTC|B TTC|变化|','|---|---:|---:|---:|']
        for row in value['per_case']:
            c=row['case'];lines.append(f'|Jnew={c["jnew"]}, Ag={c["Ag"]}|{row["A"]:.2f}|{row["B"]:.2f}|{row["change_pct"]:+.2f}%|')
    lines+=['','网络、仿真、奖励、MS=1和sigma=1保持冻结；机器统计人口是本轮唯一A/B差异，明确为本地实现选择。此结果不自动等同于完整论文复现或超过Lei；其余场景和方法仍需按相同协议比较。','']
    REPORT.write_text('\n'.join(lines),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['evaluate','report'])
    p.add_argument('--arm',choices=['A','B']);p.add_argument('--seed',type=int,choices=[84,85,86])
    p.add_argument('--checkpoint',choices=['selected','final']);a=p.parse_args()
    if a.mode=='evaluate':evaluate(a.arm,a.seed,a.checkpoint)
    else:main_report()
