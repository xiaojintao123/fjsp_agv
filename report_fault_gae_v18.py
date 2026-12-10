"""Pre-registered validation-only GAE screen and separate confirmation."""
from pathlib import Path
import argparse,json,random,statistics as st

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/fault_gae_credit_20261110'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))

def screen():
    import fault_gae_credit_v18 as w
    w.verify();scores={};models={}
    for cell in w.CELLS:
        scores[cell]={};models[cell]={}
        for seed in (87,88,89):
            folder=STAGE/'training'/cell/f'seed_{seed}'
            p=read(folder/'progress.json');assert p['status']=='complete' and p['committed_episode']==300
            rows=[json.loads(x) for x in (folder/'validation.jsonl').read_text(encoding='utf8').splitlines()]
            assert [r['episode'] for r in rows]==[100,200,300]
            scores[cell][str(seed)]=st.mean(r['mean_ttc'] for r in rows if r['episode'] in (200,300))
            ref=read(folder/'selection.json')['refs']['selected'];model=folder/ref['path']
            w.verify_checkpoint_bundle(model);assert w.sha(model/'checkpoint_manifest.json')==ref['manifest_sha256']
            models[cell][str(seed)]=dict(path=str(model),manifest_sha256=ref['manifest_sha256'])
    means={cell:st.mean(values.values()) for cell,values in scores.items()};comparisons={};qualified=[]
    for cell in ('g099','g100'):
        changes={s:(scores[cell][s]/scores['g095'][s]-1)*100 for s in scores[cell]}
        average=(means[cell]/means['g095']-1)*100
        passed=average<=-3. and max(changes.values())<=2.
        comparisons[cell]=dict(change_pct=average,seed_changes_pct=changes,screen_passed=passed)
        if passed:qualified.append(cell)
    chosen=min(qualified,key=lambda cell:(means[cell],w.CELLS[cell])) if qualified else None
    value=dict(status='complete',scores=scores,means=means,comparisons=comparisons,selected_cell=chosen,
        locked_models=models,score_rule='mean validation TTC at200 and300 across all3 training seeds',
        plan_sha256=w.sha(STAGE/'plan.json'),all_variants_retained=True,formal_retraining_started=False)
    if (STAGE/'selection.json').exists():assert read(STAGE/'selection.json')==value
    else:w.atomic(STAGE/'selection.json',value)

def confirm(cell,seed):
    import fault_gae_credit_v18 as w
    w.verify();selection=read(STAGE/'selection.json');assert selection['selected_cell'] is not None
    assert cell in ('g095',selection['selected_cell'])
    lock=selection['locked_models'][cell][str(seed)];path=Path(lock['path'])
    assert w.sha(path/'checkpoint_manifest.json')==lock['manifest_sha256']
    agents=w.load_model(path,cell);rows=[]
    folder=STAGE/'confirmation'/cell/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
    for ci,case in enumerate(read(STAGE/'plan.json')['cases']):
        for s in range(77000,77005):
            target=folder/f'case_{ci}_seed_{s}.json'
            if target.exists():row=read(target)
            else:
                r=w.checked_episode(agents,case,s)
                row=dict(case_index=ci,seed=s,ttc=r[0],done=r[-1]['done'],workload_fingerprint=r[-1]['workload_fingerprint']);w.atomic(target,row)
            rows.append(row);w.atomic(folder/'progress.json',dict(status='running',completed=len(rows),total=30))
    w.verify();w.atomic(folder/'results.json',dict(status='complete',rows=rows,mean_ttc=st.mean(r['ttc'] for r in rows),checkpoint=lock))
    w.atomic(folder/'progress.json',dict(status='complete',completed=30,total=30))

def report():
    import fault_gae_credit_v18 as w
    w.verify();screening=read(STAGE/'selection.json');cell=screening['selected_cell'];confirmation=None
    if cell:
        data={v:{s:read(STAGE/'confirmation'/v/f'seed_{s}/results.json') for s in (87,88,89)} for v in ('g095',cell)}
        pairs=[]
        for s in (87,88,89):
            a={(r['case_index'],r['seed']):r for r in data['g095'][s]['rows']};b={(r['case_index'],r['seed']):r for r in data[cell][s]['rows']}
            assert a.keys()==b.keys() and len(a)==30
            for key in a:
                assert a[key]['workload_fingerprint']==b[key]['workload_fingerprint']
                pairs.append(dict(training_seed=s,instance_seed=key[1],a=a[key]['ttc'],b=b[key]['ttc']))
        means={v:st.mean(x['mean_ttc'] for x in values.values()) for v,values in data.items()}
        changes={s:(data[cell][s]['mean_ttc']/data['g095'][s]['mean_ttc']-1)*100 for s in (87,88,89)}
        blocks={v:[[sum(p[v] for p in pairs if p['training_seed']==s and p['instance_seed']==i) for i in range(77000,77005)] for s in (87,88,89)] for v in ('a','b')}
        rng=random.Random(2026111018);draws=[]
        for _ in range(20000):
            ts=[rng.randrange(3) for _ in range(3)];ins=[rng.randrange(5) for _ in range(5)]
            values={v:sum(blocks[v][t][i] for t in ts for i in ins) for v in blocks};draws.append((values['b']/values['a']-1)*100)
        draws.sort()
        confirmation=dict(means=means,change_pct=(means[cell]/means['g095']-1)*100,seed_changes=changes,
            wins=sum(p['b']<p['a']-1e-7 for p in pairs),losses=sum(p['b']>p['a']+1e-7 for p in pairs),pairs=90,
            exploratory_interval95=[draws[500],draws[19500]],uncertainty='3 training seeds x5 shared instance clusters, six fixed cases; exploratory')
    result=dict(status='complete',pilot_models=9,pilot_training_episodes=2700,schedule_horizon=2000,
        screening=screening,confirmation=confirmation,formal_2000_retraining_started=False,
        scope='short local GAE sensitivity screen, not full paper reproduction or proof of superiority over Lei',
        original_test_sets_used=False,reserved99001_used=False,all_results_retained=True)
    w.atomic(STAGE/'results.json',result)
    lines=['# GAE信用分配单因素筛选（v18）','',
        '只改变三智能体的GAE lambda（0.95/0.99/1.0）。MS=1、sigma=1、gamma=.99、网络、奖励、仿真及其他公开配置保持冻结；lambda是已明确标注的本地训练细节，不称为已确认作者参数或bug修复。每个新seed87/88/89各训练三条件300回合，共2700回合；学习率采用2000回合日程的前300回合。','',
        '|条件|200/300验证均值|相对0.95|各seed变化|','|---|---:|---:|---|']
    lines.append(f'|g095|{screening["means"]["g095"]:.2f}|基准|—|')
    for v,r in screening['comparisons'].items():lines.append(f'|{v}|{screening["means"][v]:.2f}|{r["change_pct"]:+.2f}%|{r["seed_changes_pct"]}|')
    lines+=['','完整三条件均保留。事先登记晋级门槛为均值降低至少3%，且任一seed退化不超过2%；这是本地筛选规则，不是论文性能要求。选中条件后再打开77000–77004确认实例；没有条件通过则不打开。','',f'新确认：{confirmation}','',
        '本轮无正式2000回合模型，不以既有测试集选模型，不据300回合结果宣称超过Lei。后续是否进入完整预算独立确认，需要依据本轮全部结果审查。','']
    (ROOT.parent/'output/GAE信用分配筛选-v18-2026-11-10.md').write_text('\n'.join(lines),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['screen','confirm','report']);p.add_argument('--cell');p.add_argument('--seed',type=int);a=p.parse_args()
    if a.mode=='screen':screen()
    elif a.mode=='confirm':confirm(a.cell,a.seed)
    else:report()
