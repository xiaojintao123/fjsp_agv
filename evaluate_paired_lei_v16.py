"""New-instance paired comparison; both main A and exploratory B are retained."""
from pathlib import Path
import argparse,random,statistics as st
import paired_lei_common_v16 as c

def evaluate(method,seed,label):
    c.verify();plan=c.read(c.STAGE/'plan.json');lock=c.read(c.STAGE/'evaluation_lock.json')['models'][f'{method}/{seed}/{label}']
    path=Path(lock['model_path']);c.verify_bundle(path);assert c.sha(path/'checkpoint_manifest.json')==lock['manifest_sha256']
    folder=c.STAGE/'evaluation'/label/method/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
    if label=='final':
        other=c.read(c.STAGE/'evaluation_lock.json')['models'][f'{method}/{seed}/selected']
        source=c.STAGE/'evaluation/selected'/method/f'seed_{seed}/results.json'
        if other==lock and source.exists():
            result=c.read(source);assert result['checkpoint']==lock
            c.atomic(folder/'results.json',dict(result,label=label,reused=True));c.atomic(folder/'progress.json',dict(status='complete',completed=120,total=120,reused=True));return
    protocol=dict(method=method,seed=seed,label=label,checkpoint=lock,plan_sha256=c.sha(c.STAGE/'plan.json'))
    if (folder/'protocol.json').exists():assert c.read(folder/'protocol.json')==protocol
    else:c.atomic(folder/'protocol.json',protocol)
    if method=='Lei':
        import train_paired_lei_v16 as d
        import evaluate_drl_comparison_v8 as ev
        _,agents,_=ev.load_ppo('Lei',path)
        def one(case,s):
            r=d.episode(agents,case,s)
            return dict(ttc=r[0],done=r[-1]['done'],independent_ttc=r[-1]['independent_ttc'],workload_fingerprint=r[-1]['workload_fingerprint'])
    else:
        import fault_full_budget_v14 as w
        w.verify();agents=w.load_model(path,method)
        def one(case,s):
            r=w.checked_episode(agents,case,s)
            return dict(ttc=r[0],done=r[-1]['done'],independent_ttc=r[-1]['independent_ttc'],workload_fingerprint=r[-1]['workload_fingerprint'])
    rows=[]
    for ci,case in enumerate(plan['cases']):
        for s in plan['evaluation_seeds']:
            target=folder/f'case_{ci}_seed_{s}.json'
            if target.exists():row=c.read(target)
            else:row=dict(case_index=ci,case=case,instance_seed=s,**one(case,s));c.atomic(target,row)
            assert row['done'] and abs(row['ttc']-row['independent_ttc'])<=1e-7
            rows.append(row);c.atomic(folder/'progress.json',dict(status='running',completed=len(rows),total=120))
            print(f'{method} {seed} {label} evaluation {len(rows)}/120',flush=True)
    c.verify();c.atomic(folder/'results.json',dict(status='complete',method=method,seed=seed,label=label,
        checkpoint=lock,rows=rows,mean_ttc=st.mean(r['ttc'] for r in rows),reused=False))
    c.atomic(folder/'progress.json',dict(status='complete',completed=120,total=120))

def report():
    c.verify();plan=c.read(c.STAGE/'plan.json');summary={}
    for label in ('selected','final'):
        data={m:{s:c.read(c.STAGE/'evaluation'/label/m/f'seed_{s}/results.json') for s in (84,85,86)} for m in ('A','B','Lei')}
        label_result={}
        for method in ('A','B'):
            pairs=[]
            for seed in (84,85,86):
                main={(r['case_index'],r['instance_seed']):r for r in data[method][seed]['rows']}
                lei={(r['case_index'],r['instance_seed']):r for r in data['Lei'][seed]['rows']}
                assert main.keys()==lei.keys() and len(main)==120
                for key in main:
                    assert main[key]['workload_fingerprint']==lei[key]['workload_fingerprint']
                    pairs.append(dict(seed=seed,case_index=key[0],instance_seed=key[1],main=main[key]['ttc'],lei=lei[key]['ttc']))
            means=dict(main=st.mean(r['main'] for r in pairs),Lei=st.mean(r['lei'] for r in pairs))
            blocks={name:[[sum(r[name] for r in pairs if r['seed']==s and r['instance_seed']==i) for i in plan['evaluation_seeds']] for s in (84,85,86)] for name in ('main','lei')}
            rng=random.Random(2026110816);draws=[]
            for _ in range(20000):
                ms=[rng.randrange(3) for _ in range(3)];ins=[rng.randrange(20) for _ in range(20)]
                totals={name:sum(blocks[name][m][i] for m in ms for i in ins) for name in blocks}
                draws.append((totals['main']/totals['lei']-1)*100)
            draws.sort();wins=sum(r['main']<r['lei']-1e-7 for r in pairs);losses=sum(r['main']>r['lei']+1e-7 for r in pairs)
            per_seed={str(s):dict(main=data[method][s]['mean_ttc'],Lei=data['Lei'][s]['mean_ttc'],
                main_relative_to_Lei_pct=(data[method][s]['mean_ttc']/data['Lei'][s]['mean_ttc']-1)*100) for s in (84,85,86)}
            per_case=[]
            for ci,case in enumerate(plan['cases']):
                rows=[r for r in pairs if r['case_index']==ci];a=st.mean(r['main'] for r in rows);b=st.mean(r['lei'] for r in rows)
                per_case.append(dict(case=case,main=a,Lei=b,main_relative_to_Lei_pct=(a/b-1)*100))
            label_result[method]=dict(means=means,main_relative_to_Lei_pct=(means['main']/means['Lei']-1)*100,
                paired_wins=wins,paired_losses=losses,paired_ties=360-wins-losses,paired_win_rate=wins/360,
                interval95=[draws[500],draws[19500]],per_seed=per_seed,per_case=per_case,
                uncertainty='exploratory crossed paired bootstrap over3 training seeds and20 common instance-seed clusters; six cases fixed',
                mean_paper_sp_pct=st.mean((r['lei']-r['main'])/r['main']*100 for r in pairs) if all(r['main']>0 for r in pairs) else None)
        summary[label]=label_result
    c.atomic(c.STAGE/'results.json',dict(status='complete',results=summary,additional_Lei_models=3,additional_training_episodes=6000,
        reused_main_models=6,training_seeds=[84,85,86],all_seeds_retained=True,scope='fault-only paired main A/B versus locally defined Lei',
        model_selection='same fixed validation and local1500-2000 late interval, plus episode2000',reserved_99001_99020_used=False))
    lines=['# 故障主方法与Lei三seed匹配对照（v16）','',
        'A为冻结参考主方法，B为RMS人口候选，二者都保留。Lei保持原本地适配算法不变，补训练seed84/85/86各2000回合；验证、后期选模规则及新评估实例与主方法一致。此结果仅覆盖故障场景，不等同四类场景和全部比较算法。','',
        '|口径|主方法|主方法TTC|Lei TTC|主方法相对Lei|主方法胜/负/平|探索性95%区间|','|---|---|---:|---:|---:|---|---|']
    for label,arms in summary.items():
        for arm,r in arms.items():
            lo,hi=r['interval95'];lines.append(f'|{label}|{arm}|{r["means"]["main"]:.2f}|{r["means"]["Lei"]:.2f}|{r["main_relative_to_Lei_pct"]:+.2f}%|{r["paired_wins"]}/{r["paired_losses"]}/{r["paired_ties"]}|[{lo:+.2f}%, {hi:+.2f}%]|')
    lines+=['','相对变化负值表示主方法TTC更低。逐实例SP另在JSON保存，不与均值TTC比率混用。区间仅有3训练seed，按种子及共享实例簇配对；360对不视为360次独立训练。全部逐seed、逐工况结果见results.json，正负结果均保留。','']
    (c.ROOT.parent/'output/故障主方法-Lei三seed匹配对照-v16-2026-11-08.md').write_text('\n'.join(lines),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['evaluate','report']);p.add_argument('--method',choices=['A','B','Lei'])
    p.add_argument('--seed',type=int,choices=[84,85,86]);p.add_argument('--checkpoint',choices=['selected','final']);a=p.parse_args()
    if a.mode=='report':report()
    else:evaluate(a.method,a.seed,a.checkpoint)
