"""Validation-only screening and separately held confirmation of the EATP pilot."""
from pathlib import Path
import argparse
import json
import random
import statistics as st

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/eatp_short_training_20261111'


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def screen():
    import eatp_short_v24 as w
    w.verify();plan=read(STAGE/'plan.json');scores={};models={};initial={}
    for cell in w.CELLS:
        scores[cell]={};models[cell]={}
        for seed in plan['training_seeds']:
            folder=STAGE/'training'/cell/f'seed_{seed}'
            p=read(folder/'progress.json');assert p['status']=='complete' and p['committed_episode']==300
            rows=[json.loads(x) for x in (folder/'validation.jsonl').read_text(encoding='utf8').splitlines()]
            assert [r['episode'] for r in rows]==[100,200,300]
            assert all(len(r['rows'])==30 and all(x['done'] for x in r['rows']) for r in rows)
            scores[cell][str(seed)]=st.mean(r['mean_ttc'] for r in rows if r['episode'] in (200,300))
            initial[(cell,seed)]=read(folder/'initial_parameters.json')['signatures']
            refs=read(folder/'selection.json')['refs'];models[cell][str(seed)]={}
            for label in ('selected','final'):
                ref=refs[label];path=folder/ref['path'];w.verify_checkpoint_bundle(path)
                assert w.sha(path/'checkpoint_manifest.json')==ref['manifest_sha256']
                models[cell][str(seed)][label]=dict(path=str(path),episode=ref['episode'],manifest_sha256=ref['manifest_sha256'])
    for seed in plan['training_seeds']:assert initial[('literal',seed)]==initial[('pickup_prefix',seed)]
    means={c:st.mean(s.values()) for c,s in scores.items()}
    changes={s:(scores['pickup_prefix'][s]/scores['literal'][s]-1)*100 for s in scores['literal']}
    delta=(means['pickup_prefix']/means['literal']-1)*100
    passed=delta<=-3 and max(changes.values())<=2
    value=dict(status='complete',scores=scores,means=means,change_pct=delta,seed_changes_pct=changes,
               screen_passed=passed,selected_cell='pickup_prefix' if passed else None,locked_models=models,
               plan_sha256=w.sha(STAGE/'plan.json'),score_rule='mean validation TTC at episodes200 and300 across3 seeds',
               final_episode300_mandatory=True,paired_initialization_verified=True,formal_training_started=False)
    if (STAGE/'selection.json').exists():assert read(STAGE/'selection.json')==value
    else:w.atomic(STAGE/'selection.json',value)


def confirm(cell,seed):
    import eatp_short_v24 as w
    w.verify();selection=read(STAGE/'selection.json');plan=read(STAGE/'plan.json')
    assert selection['screen_passed'] and cell in w.CELLS and seed in plan['training_seeds']
    root=STAGE/'confirmation'/cell/f'seed_{seed}';root.mkdir(parents=True,exist_ok=True)
    all_labels={};cache={}
    for label in ('selected','final'):
        lock=selection['locked_models'][cell][str(seed)][label]
        path=Path(lock['path']);assert w.sha(path/'checkpoint_manifest.json')==lock['manifest_sha256']
        w.verify_checkpoint_bundle(path)
        if str(path) in cache:
            all_labels[label]=dict(checkpoint=lock,rows=cache[str(path)],reused_identical_checkpoint=True)
            continue
        agents=w.load_model(path,cell);before=w.base.initial_signatures(agents)
        norm=w.copy.deepcopy(w.sa.state_norm_state_dict());rows=[]
        for ci,case in enumerate(plan['cases']):
            for instance in plan['confirmation_seeds']:
                target=root/label/f'case_{ci}_seed_{instance}.json'
                if target.exists():
                    row=read(target);assert row['checkpoint']==lock and row['case_index']==ci and row['seed']==instance
                else:
                    r=w.checked_episode(agents,case,instance)
                    row=dict(checkpoint=lock,case_index=ci,case=case,seed=instance,ttc=r[0],done=r[-1]['done'],
                             workload_fingerprint=r[-1]['workload_fingerprint'],independent_ttc=r[-1]['independent_ttc'],
                             EATP_semantic=cell,EATP_channel_checks=r[-1]['EATP_channel_checks'])
                    w.atomic(target,row)
                rows.append(row)
                w.atomic(root/'progress.json',dict(status='running',label=label,completed=len(rows),total=30))
        from main_followup_common_v15 import norm_equal
        norm_equal(norm,w.sa.state_norm_state_dict(),w.np)
        assert before==w.base.initial_signatures(agents)
        cache[str(path)]=rows
        all_labels[label]=dict(checkpoint=lock,rows=rows,reused_identical_checkpoint=False)
    w.atomic(root/'results.json',dict(status='complete',labels=all_labels,parameters_and_normalizers_frozen=True,
             unique_evaluation_schedules=sum(len(v) for v in cache.values()),labelled_rows=60))
    w.atomic(root/'progress.json',dict(status='complete',completed=60,total=60))
    w.verify()


def summarize_confirmation(data,label,seeds,instances):
    pairs=[]
    for seed in seeds:
        a=data[('literal',seed)]['labels'][label]['rows'];b=data[('pickup_prefix',seed)]['labels'][label]['rows']
        assert len(a)==len(b)==30
        for x,y in zip(a,b):
            assert (x['case_index'],x['seed'])==(y['case_index'],y['seed'])
            assert x['workload_fingerprint']==y['workload_fingerprint']
            pairs.append(dict(seed=seed,instance=x['seed'],baseline=x['ttc'],alternative=y['ttc']))
    def metric(rr):
        a=st.mean(r['baseline'] for r in rr);b=st.mean(r['alternative'] for r in rr)
        return dict(baseline_mean_ttc=a,prefix_mean_ttc=b,change_pct=(b/a-1)*100,
                    wins=sum(r['alternative']<r['baseline']-1e-7 for r in rr),
                    losses=sum(r['alternative']>r['baseline']+1e-7 for r in rr),n=len(rr))
    out=metric(pairs);out['per_seed']={str(s):metric([r for r in pairs if r['seed']==s]) for s in seeds}
    rng=random.Random(2026111124);draws=[]
    for _ in range(10000):
        ss=rng.choices(seeds,k=len(seeds));ii=rng.choices(instances,k=len(instances))
        chosen=[r for s in ss for i in ii for r in pairs if r['seed']==s and r['instance']==i]
        draws.append((sum(r['alternative'] for r in chosen)/sum(r['baseline'] for r in chosen)-1)*100)
    draws.sort();out['exploratory_interval95']=[draws[250],draws[9750]]
    return out


def report():
    import eatp_short_v24 as w
    w.verify();plan=read(STAGE/'plan.json');selection=read(STAGE/'selection.json');confirmation=None
    for seed in plan['training_seeds']:
        for cell in w.CELLS:
            folder=STAGE/'training'/cell/f'seed_{seed}'
            history=[json.loads(x) for x in (folder/'history.jsonl').read_text(encoding='utf8').splitlines()]
            assert [r['episode'] for r in history]==list(range(1,301)) and all(r['done'] for r in history)
    unique=0
    if selection['screen_passed']:
        data={(c,s):read(STAGE/'confirmation'/c/f'seed_{s}/results.json') for c in w.CELLS for s in plan['training_seeds']}
        confirmation={label:summarize_confirmation(data,label,plan['training_seeds'],plan['confirmation_seeds']) for label in ('selected','final')}
        unique=sum(r['unique_evaluation_schedules'] for r in data.values())
    result=dict(status='complete',models=6,training_episodes=1800,preflight_training_episodes=32,
                validation_schedules=540,screening=selection,confirmation=confirmation,
                confirmation_unique_schedules=unique,formal_2000_training_started=False,
                Lei_or_other_baselines_changed=False,author_EATP_interpretation_confirmed=False,
                scope='short semantic interpretation validation, not proof of paper superiority or full-budget performance',
                reserved99001_instances_used=False,all_results_retained=True)
    w.atomic(STAGE/'results.json',result)
    lines=['# EATP一致定义从头短训验证（v24）','',
           '原定义与取料前缀各用新seed90/91/92从头训练300回合，共6模型1800回合。各自建立新的归一化统计，每100回合用固定83000–83004实例、六故障工况验证；学习率按2000回合日程的前300回合执行。公共网络、状态维度、奖励、TS/MS/AS=5/1/5、sigma=1及MUC6400/批512/复用8保持一致。',
           '', '取料前缀仍为本地语义解释，不是已确认的作者修复；本轮不包含Lei重训，不宣称取得论文整体优势。',
           '', '|条件|第200/300回合跨seed验证均值|','|---|---:|']
    for cell in w.CELLS:lines.append(f'|{cell}|{selection["means"][cell]:.2f}|')
    lines+=['',f'前缀变化：{selection["change_pct"]:+.2f}%；逐seed：{selection["seed_changes_pct"]}。',
            '', '预登记筛选门槛：均值降低至少3%，且任一seed退化不超过2%。结果：'+('通过' if selection['screen_passed'] else '未通过，未打开确认实例')+'。',
            '', f'独立确认（同时报告200/300固定选模与第300回合）：{confirmation}',
            '', '全部六模型、负结果、完整曲线及检查点保留。技术预检32训练回合、24次验证及1次采样另计；包含连续/恢复逐位一致、原控制训练前缀一致、配对初始化、actor/critic更新、语义字段和密度核查。正式2000回合重训未自动启动。']
    target=ROOT.parent/'output/EATP一致定义从头短训验证-v24-2026-11-11.md';target.write_text('\n'.join(lines)+'\n',encoding='utf8')
    w.atomic(STAGE/'completion_audit.json',dict(status='passed',models=6,training_episodes=1800,
             paired_initialization_verified=True,continuous_and_resumed_equal=True,validation_schedules=540,
             preflight_training_episodes=32,confirmation_unique_schedules=unique,
             public_settings_unchanged=True,old_sources_and_baselines_preserved=True,report=str(target),report_sha256=w.sha(target)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['screen','confirm','report'])
    p.add_argument('--cell',choices=['literal','pickup_prefix']);p.add_argument('--seed',type=int);a=p.parse_args()
    if a.mode=='screen':screen()
    elif a.mode=='confirm':confirm(a.cell,a.seed)
    else:report()
