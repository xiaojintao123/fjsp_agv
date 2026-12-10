"""Lock all twelve models before any new test instance is opened."""
from pathlib import Path
import argparse
import copy
import json
import math
import random
import statistics as st

import eatp_full_common_v25 as c


def audit_and_lock():
    plan=c.verify();models={};training=[]
    for method in c.METHODS:
        for cell in c.CELLS:
            for seed in plan['training_seeds']:
                folder=c.folder(method,cell,seed)
                progress=c.read(folder/'progress.json')
                assert progress['status']=='complete' and progress['committed_episode']==2000
                h=[json.loads(x) for x in (folder/'history.jsonl').read_text(encoding='utf8').splitlines()]
                v=[json.loads(x) for x in (folder/'validation.jsonl').read_text(encoding='utf8').splitlines()]
                assert [r['episode'] for r in h]==list(range(1,2001)) and all(r['done'] and math.isfinite(r['ttc']) for r in h)
                assert [r['episode'] for r in v]==list(range(100,2001,100)) and all(len(r['rows'])==30 for r in v)
                refs=c.read(folder/'selection.json')['refs']
                for label in ('selected','final'):
                    ref=refs[label];path=folder/ref['path'];c.verify_bundle(path)
                    assert c.sha(path/'checkpoint_manifest.json')==ref['manifest_sha256']
                    if label=='selected':assert 1500<=ref['episode']<=2000
                    else:assert ref['episode']==2000
                    models[f'{method}/{cell}/{seed}/{label}']=dict(path=str(path),episode=ref['episode'],manifest_sha256=ref['manifest_sha256'])
                training.append(dict(method=method,cell=cell,seed=seed,episodes=2000,updates=h[-1]['updates'],
                                     selected_episode=refs['selected']['episode']))
    value=dict(status='locked',models=models,training=training,plan_sha256=c.sha(c.STAGE/'plan.json'),
               all_twelve_models_complete=True,test_instances_opened=False)
    target=c.STAGE/'evaluation_lock.json'
    if target.exists():assert c.read(target)==value
    else:c.atomic(target,value)
    c.atomic(c.STAGE/'training_audit.json',dict(status='passed',models=12,total_episodes=24000,
             new_main_episodes=10200,new_Lei_episodes=12000,prior_main_episodes=1800,training=training))


def evaluate(method,cell,seed):
    p=c.verify();locks=c.read(c.STAGE/'evaluation_lock.json');assert locks['all_twelve_models_complete']
    if method=='main':
        import train_eatp_full_main_v25 as w
        def one(agents,case,instance):return w.checked_episode(agents,case,instance)
        signature=w.initial_signatures
    else:
        import train_eatp_full_lei_v25 as w
        def one(agents,case,instance):return w.episode(agents,case,instance)
        signature=w.prior.state_signatures
    root=c.STAGE/'evaluation'/method/cell/f'seed_{seed}'
    groups={};cache={};unique=0
    for label in ('selected','final'):
        lock=locks['models'][f'{method}/{cell}/{seed}/{label}'];path=Path(lock['path'])
        c.verify_bundle(path);assert c.sha(path/'checkpoint_manifest.json')==lock['manifest_sha256']
        if str(path) in cache:
            groups[label]=dict(checkpoint=lock,rows=cache[str(path)],reused_identical_checkpoint=True)
            c.atomic(root/'progress.json',dict(status='running',completed=240,total=240,label=label))
            continue
        agents=w.load_model(path,cell);before=signature(agents);norm=copy.deepcopy(w.sa.state_norm_state_dict());rows=[]
        for ci,case in enumerate(p['cases']):
            for instance in p['test_seeds']:
                target=root/label/f'case_{ci}_seed_{instance}.json'
                identity=dict(method=method,cell=cell,training_seed=seed,case_index=ci,case=case,
                              instance_seed=instance,checkpoint=lock,plan_sha256=c.sha(c.STAGE/'plan.json'))
                if target.exists():
                    row=c.read(target);assert all(row[k]==v for k,v in identity.items())
                else:
                    r=one(agents,case,instance);info=r[-1]
                    assert info['done'] and math.isfinite(r[0]) and abs(r[0]-info['independent_ttc'])<=1e-7
                    row=dict(identity,ttc=r[0],independent_ttc=info['independent_ttc'],done=True,
                        workload_fingerprint=info['workload_fingerprint'],EATP_semantic=info['EATP_semantic'],
                        EATP_channel_checks=info['EATP_channel_checks'])
                    c.atomic(target,row)
                rows.append(row)
                c.atomic(root/'progress.json',dict(status='running',completed=(0 if label=='selected' else 120)+len(rows),
                                                  total=240,label=label,unique_completed=unique+len(rows)))
        from main_followup_common_v15 import norm_equal
        norm_equal(norm,w.sa.state_norm_state_dict(),w.np);assert before==signature(agents)
        cache[str(path)]=rows;unique+=len(rows)
        groups[label]=dict(checkpoint=lock,rows=rows,reused_identical_checkpoint=False)
    c.atomic(root/'results.json',dict(status='complete',groups=groups,labelled_schedules=240,
             unique_schedules=unique,model_and_normalizers_unchanged=True))
    c.atomic(root/'progress.json',dict(status='complete',completed=240,total=240,unique_completed=unique))
    c.verify()


def metric(pairs,plan):
    baseline=st.mean(r['baseline'] for r in pairs);alternative=st.mean(r['alternative'] for r in pairs)
    out=dict(n=len(pairs),baseline_mean_ttc=baseline,alternative_mean_ttc=alternative,
             change_pct=(alternative/baseline-1)*100,
             wins=sum(r['alternative']<r['baseline']-1e-7 for r in pairs),
             losses=sum(r['alternative']>r['baseline']+1e-7 for r in pairs),
             ties=sum(abs(r['alternative']-r['baseline'])<=1e-7 for r in pairs))
    def simple(rr):
        a=st.mean(r['baseline'] for r in rr);b=st.mean(r['alternative'] for r in rr)
        return dict(baseline_mean_ttc=a,alternative_mean_ttc=b,change_pct=(b/a-1)*100)
    out['per_seed']={str(s):simple([r for r in pairs if r['training_seed']==s]) for s in plan['training_seeds']}
    out['per_case']={str(i):simple([r for r in pairs if r['case_index']==i]) for i in range(6)}
    blocks={(s,i):(sum(r['baseline'] for r in pairs if r['training_seed']==s and r['instance_seed']==i),
                   sum(r['alternative'] for r in pairs if r['training_seed']==s and r['instance_seed']==i))
            for s in plan['training_seeds'] for i in plan['test_seeds']}
    rng=random.Random(2026111225);draws=[]
    for _ in range(20000):
        ss=rng.choices(plan['training_seeds'],k=3);ii=rng.choices(plan['test_seeds'],k=20)
        a=sum(blocks[(s,i)][0] for s in ss for i in ii);b=sum(blocks[(s,i)][1] for s in ss for i in ii)
        draws.append((b/a-1)*100)
    draws.sort();out['exploratory_interval95']=[draws[500],draws[19500]]
    return out


def report():
    p=c.verify();data={};unique=0
    for method in c.METHODS:
        for cell in c.CELLS:
            for seed in p['training_seeds']:
                r=c.read(c.STAGE/'evaluation'/method/cell/f'seed_{seed}/results.json')
                assert r['status']=='complete' and r['model_and_normalizers_unchanged']
                unique+=r['unique_schedules']
                for label in ('selected','final'):
                    assert len(r['groups'][label]['rows'])==120
                    for row in r['groups'][label]['rows']:
                        key=(method,cell,seed,label,row['case_index'],row['instance_seed'])
                        assert key not in data and row['done'];data[key]=row
    assert len(data)==2880
    for ci in range(6):
        for instance in p['test_seeds']:
            assert len({r['workload_fingerprint'] for k,r in data.items() if k[-2:]==(ci,instance)})==1
    comparisons={}
    for label in ('selected','final'):
        for cell in c.CELLS:
            pairs=[]
            for seed in p['training_seeds']:
                for ci in range(6):
                    for instance in p['test_seeds']:
                        main=data[('main',cell,seed,label,ci,instance)]['ttc']
                        lei=data[('Lei',cell,seed,label,ci,instance)]['ttc']
                        pairs.append(dict(training_seed=seed,case_index=ci,instance_seed=instance,baseline=lei,alternative=main))
            m=metric(pairs,p)
            m['mean_paper_SP_pct']=st.mean((r['baseline']-r['alternative'])/r['alternative']*100 for r in pairs) if all(r['alternative']>0 for r in pairs) else None
            m['zero_main_TTC_count']=sum(r['alternative']==0 for r in pairs)
            comparisons[f'{cell}/{label}']=m
    semantic={}
    for method in c.METHODS:
        for label in ('selected','final'):
            pairs=[dict(training_seed=s,case_index=ci,instance_seed=i,
                        baseline=data[(method,'literal',s,label,ci,i)]['ttc'],
                        alternative=data[(method,'pickup_prefix',s,label,ci,i)]['ttc'])
                   for s in p['training_seeds'] for ci in range(6) for i in p['test_seeds']]
            semantic[f'{method}/{label}']=metric(pairs,p)
    result=dict(status='complete',comparisons_main_vs_Lei=comparisons,semantic_effects=semantic,
                cumulative_model_training_episodes=24000,new_training_episodes=22200,prior_main_episodes=1800,
                evaluation_labelled_rows=2880,unique_test_schedules=unique,
                scope='fault family only; two explicit EATP interpretations; no claim of entire-paper superiority',
                EATP_author_interpretation_confirmed=False,all_seeds_and_results_retained=True,
                new_training_seed_independence=False,new_instance_test_independence=True,reserved99001_used=False)
    c.atomic(c.STAGE/'results.json',result)
    lines=['# 完整预算EATP语义与Lei匹配对照（v25）','',
           '主方法/Lei × 原定义/取料前缀 × seed90/91/92，共12个2000回合模型。主方法从已审计的300回合状态继续；保留完整优化器、缓存、归一化、随机数与2000回合学习率日程，原v24不变。累计24000回合，新增22200回合。',
           '', '全部12模型训练完成，按预登记1500–2000固定验证选模并保留第2000回合；全部模型锁定后才打开85000–85019新实例、六故障工况。相同检查点复用排程。',
           '', '|语义/口径|主方法TTC|Lei TTC|主方法相对Lei|主方法胜/负/平|探索性95%区间|','|---|---:|---:|---:|---|---|']
    for key,m in comparisons.items():
        lo,hi=m['exploratory_interval95']
        lines.append(f'|{key}|{m["alternative_mean_ttc"]:.2f}|{m["baseline_mean_ttc"]:.2f}|{m["change_pct"]:+.2f}%|{m["wins"]}/{m["losses"]}/{m["ties"]}|[{lo:+.2f}%, {hi:+.2f}%]|')
    lines+=['','主方法相对Lei变化负值才表示主方法更好。每口径360对不是360次独立训练；selected和final可能复用同一检查点。SP逐实例按(Lei-main)/main另算，不能与均值TTC比率混用。',
            '', '取料前缀仍未获作者确认。三个训练seed曾用于短训筛选，故这不是新训练seed的独立确认；独立性来自此前未打开的新测试实例。区间仅重采样3训练seed与20共享实例簇，六工况固定。',
            '', '本轮仅覆盖故障家族和Lei，不能单独称整篇论文及全部算法都已经领先。完整逐seed、逐工况、语义对照、SP与所有结果见results.json。']
    target=c.ROOT.parent/'output/完整预算EATP与Lei匹配对照-v25-2026-11-12.md'
    target.write_text('\n'.join(lines)+'\n',encoding='utf8')
    c.atomic(c.STAGE/'completion_audit.json',dict(status='passed',models=12,total_training_episodes=24000,
        main_prior_episodes=1800,new_training_episodes=22200,labelled_test_rows=2880,unique_test_schedules=unique,
        all_models_locked_before_testing=True,workload_fingerprints_paired=True,report=str(target),report_sha256=c.sha(target)))
    c.verify()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['lock','evaluate','report'])
    p.add_argument('--method',choices=c.METHODS);p.add_argument('--cell',choices=c.CELLS);p.add_argument('--seed',type=int);a=p.parse_args()
    if a.mode=='lock':audit_and_lock()
    elif a.mode=='evaluate':evaluate(a.method,a.cell,a.seed)
    else:report()
