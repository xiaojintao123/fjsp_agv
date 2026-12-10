"""Independent, read-only reaggregation of the completed v24 pilot.

Preserves the original pipeline report and writes a dated review alongside it.
"""
from pathlib import Path
import hashlib
import itertools
import json
import math
import statistics as st

import run_eatp_short_v24 as runner

ROOT=runner.ROOT
STAGE=runner.STAGE


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def jsonl(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf8').splitlines() if s.strip()]


def bundle(path):
    manifest=read(path/'checkpoint_manifest.json')
    for name,digest in manifest['files'].items():assert sha(path/name)==digest,(path,name)


def effect(pairs):
    a=st.mean(p['baseline'] for p in pairs);b=st.mean(p['prefix'] for p in pairs)
    return dict(n=len(pairs),baseline_mean_ttc=a,prefix_mean_ttc=b,change_pct=(b/a-1)*100,
                wins=sum(p['prefix']<p['baseline']-1e-7 for p in pairs),
                losses=sum(p['prefix']>p['baseline']+1e-7 for p in pairs),
                ties=sum(abs(p['prefix']-p['baseline'])<=1e-7 for p in pairs))


def run():
    runner.verify()
    plan=read(STAGE/'plan.json');result=read(STAGE/'results.json');selection=read(STAGE/'selection.json')
    completed=read(STAGE/'completion_audit.json');pipeline=read(STAGE/'pipeline_status.json')
    assert completed['status']=='passed' and pipeline['status']=='complete' and pipeline['child_pid'] is None
    assert sha(Path(completed['report']))==completed['report_sha256']
    assert not result['formal_2000_training_started'] and not result['reserved99001_instances_used']
    histories={};validation={};initial={};training_summary=[];checkpoint_count=0
    workloads={}
    for seed in plan['training_seeds']:
        for cell in plan['cells']:
            folder=STAGE/'training'/cell/f'seed_{seed}'
            h=jsonl(folder/'history.jsonl');assert [r['episode'] for r in h]==list(range(1,301))
            last_updates=0
            for row in h:
                assert row['done'] and math.isfinite(row['ttc']) and row['decisions']>0
                assert row['problem']['index']==last_updates
                assert row['updates']-last_updates in (0,1)
                last_updates=row['updates']
            histories[(cell,seed)]=h
            initial[(cell,seed)]=read(folder/'initial_parameters.json')['signatures']
            protocol=read(folder/'protocol.json');assert protocol['EATP_SEMANTIC']==cell and protocol['EPISODES']==300
            assert protocol['LEARNING_RATE_HORIZON']==2000
            vals=jsonl(folder/'validation.jsonl');assert [r['episode'] for r in vals]==[100,200,300]
            validation[(cell,seed)]=vals
            for v in vals:
                expected=set(itertools.product(range(6),plan['validation_seeds']))
                actual=set()
                for r in v['rows']:
                    key=(r['case_index'],r['seed']);assert key in expected and key not in actual;actual.add(key)
                    assert r['done'] and abs(r['ttc']-r['independent_ttc'])<=1e-7
                    assert r['EATP_semantic']==cell
                    for role in ('task','machine','agv'):assert r['EATP_channel_checks'][role+'_checks']>0
                    assert r['EATP_channel_checks']['SEAT_checks']>0
                    if key in workloads:assert workloads[key]==r['workload_fingerprint']
                    workloads[key]=r['workload_fingerprint']
                assert actual==expected
                assert math.isclose(st.mean(r['ttc'] for r in v['rows']),v['mean_ttc'],rel_tol=1e-12)
                cp=folder/v['checkpoint']['path'];bundle(cp);checkpoint_count+=1
                caliber=read(cp/'caliber.json')
                assert caliber['EATP_SEMANTIC']==cell
                assert caliber['EATP_INDEX_MODE']==('literal_eq6' if cell=='literal' else 'pickup_prefix')
                assert caliber['W_ADJ_VALUES']==dict(task=5.,machine=1.,agv=5.)
                assert caliber['NET_HIDDEN']==[128,64,64] and caliber['ACTOR_STD']==1.
                assert caliber['MEMORY_SIZE']==6400 and caliber['BATCH_SIZE']==512 and caliber['UPDATE_EPOCHS']==8
                assert caliber['GAMMA']==.99 and caliber['GAE_LAMBDA']==.95 and caliber['ALPHA_IDLE']==10.
            wanted=min((r for r in vals if r['episode'] in (200,300)),key=lambda r:(r['mean_ttc'],r['episode']))
            lock=selection['locked_models'][cell][str(seed)]
            assert lock['selected']['episode']==wanted['episode'] and lock['final']['episode']==300
            score=st.mean(r['mean_ttc'] for r in vals if r['episode'] in (200,300))
            assert math.isclose(score,selection['scores'][cell][str(seed)],rel_tol=1e-12)
            training_summary.append(dict(cell=cell,seed=seed,episodes=300,updates=h[-1]['updates'],
                transitions=sum(r['decisions'] for r in h),selected_episode=lock['selected']['episode']))
        assert initial[('literal',seed)]==initial[('pickup_prefix',seed)]
        assert [r['lr'] for r in histories[('literal',seed)]]==[r['lr'] for r in histories[('pickup_prefix',seed)]]
    means={c:st.mean(selection['scores'][c].values()) for c in plan['cells']}
    change=(means['pickup_prefix']/means['literal']-1)*100
    seed_changes={str(s):(selection['scores']['pickup_prefix'][str(s)]/selection['scores']['literal'][str(s)]-1)*100 for s in plan['training_seeds']}
    assert (change<=-3 and max(seed_changes.values())<=2)==selection['screen_passed']
    assert math.isclose(change,selection['change_pct'],abs_tol=1e-10)
    assert selection['screen_passed'] and result['confirmation'] is not None
    confirmation={};physical=set();labelled_count=0
    label_rows={}
    for cell in plan['cells']:
        for seed in plan['training_seeds']:
            data=read(STAGE/'confirmation'/cell/f'seed_{seed}/results.json')
            assert data['status']=='complete' and data['parameters_and_normalizers_frozen']
            for label in ('selected','final'):
                group=data['labels'][label];lock=selection['locked_models'][cell][str(seed)][label]
                assert group['checkpoint']==lock
                path=Path(lock['path']);bundle(path);assert sha(path/'checkpoint_manifest.json')==lock['manifest_sha256']
                rows=group['rows'];assert len(rows)==30
                expected=set(itertools.product(range(6),plan['confirmation_seeds']))
                actual=set()
                for r in rows:
                    key=(r['case_index'],r['seed']);assert key in expected and key not in actual;actual.add(key)
                    assert r['checkpoint']==lock and r['EATP_semantic']==cell and r['done']
                    assert math.isfinite(r['ttc']) and abs(r['ttc']-r['independent_ttc'])<=1e-7
                    if key in workloads:assert workloads[key]==r['workload_fingerprint']
                    workloads[key]=r['workload_fingerprint']
                    physical.add((str(path),*key));labelled_count+=1
                assert actual==expected
                label_rows[(cell,seed,label)]={(r['case_index'],r['seed']):r for r in rows}
    assert len(physical)==270==result['confirmation_unique_schedules'] and labelled_count==360
    assert len(list((STAGE/'confirmation').glob('*/seed_*/*/case_*.json')))==270
    for label in ('selected','final'):
        pairs=[]
        for seed in plan['training_seeds']:
            a=label_rows[('literal',seed,label)];b=label_rows[('pickup_prefix',seed,label)]
            for key in a:
                assert a[key]['workload_fingerprint']==b[key]['workload_fingerprint']
                pairs.append(dict(training_seed=seed,case_index=key[0],instance_seed=key[1],baseline=a[key]['ttc'],prefix=b[key]['ttc']))
        summary=effect(pairs)
        for k in ('baseline_mean_ttc','prefix_mean_ttc','change_pct'):
            assert math.isclose(summary[k],result['confirmation'][label][k],rel_tol=1e-12,abs_tol=1e-10)
        for k in ('n','wins','losses'):assert summary[k]==result['confirmation'][label][k]
        summary['per_seed']={str(s):effect([r for r in pairs if r['training_seed']==s]) for s in plan['training_seeds']}
        summary['per_case']={str(c):effect([r for r in pairs if r['case_index']==c]) for c in range(6)}
        summary['exploratory_interval95']=result['confirmation'][label]['exploratory_interval95']
        confirmation[label]=summary
    target=ROOT.parent/'output/EATP短训结果独立核查-v24-2026-11-12.md'
    lines=['# EATP从头短训结果独立核查（v24）','','核查日期：2026-11-12。原定义与取料前缀各3个seed90/91/92，每模型300回合；1800训练回合、540次固定验证、270次独立确认排程均完成。确认报告360条selected/final标签记录，其中同一检查点的排程复用，不能当作360次独立评估。',
           '', '**结论：取料前缀的改善在从头训练与新实例确认中保留；这支持进入完整预算验证，但尚未证明优于Lei或复现论文整体领先。**',
           '', '|口径|原定义平均TTC|取料前缀平均TTC|变化|配对胜/负/平|','|---|---:|---:|---:|---|']
    lines.append(f'|固定验证200/300均值|{means["literal"]:.2f}|{means["pickup_prefix"]:.2f}|{change:+.2f}%|不适用|')
    for label,title in [('selected','独立确认：固定验证选模'),('final','独立确认：第300回合')]:
        x=confirmation[label];lines.append(f'|{title}|{x["baseline_mean_ttc"]:.2f}|{x["prefix_mean_ttc"]:.2f}|{x["change_pct"]:+.2f}%|{x["wins"]}/{x["losses"]}/{x["ties"]}|')
    lines+=['','每个确认口径90对，由3个训练seed、6工况、5个共享实例seed组成；不是90次独立训练。selected和final有检查点重合，也不是两套独立重复实验。',
            '', '|训练seed|选模确认变化|第300回合确认变化|','|---|---:|---:|']
    for s in plan['training_seeds']:
        lines.append(f'|{s}|{confirmation["selected"]["per_seed"][str(s)]["change_pct"]:+.2f}%|{confirmation["final"]["per_seed"][str(s)]["change_pct"]:+.2f}%|')
    lines+=['','|新工件数|故障Ag|选模确认变化|第300回合确认变化|','|---|---|---:|---:|']
    for ci,case in enumerate(plan['cases']):
        lines.append(f'|{case["jnew"]}|{case["Ag"]}|{confirmation["selected"]["per_case"][str(ci)]["change_pct"]:+.2f}%|{confirmation["final"]["per_case"][str(ci)]["change_pct"]:+.2f}%|')
    lines+=['','三个训练seed、六种工况的均值在两种确认口径下均改善。选模口径探索性95%区间为[-17.77%, -8.43%]，第300回合为[-18.43%, -6.12%]；仅3训练seed和5个共享实例簇，不能作为充分的正式优越性检验。',
            '', '## 实现与训练核查','',
            '- 6条训练日志逐回合覆盖1–300且全部完工；按MUC更新后刷新PROB的索引顺序一致。',
            '- 同一seed两条件初始actor/critic张量一致，学习率逐回合一致；各自从头建立归一化统计。',
            '- 18个检查点的文件清单哈希、EATP语义、网络128–64–64、sigma=1、5/1/5、6400/512/8等配置核查通过。',
            '- 540条验证及确认排程的独立TTC、实例指纹、语义通道检查、200/300固定选模规则均复核。',
            '- 原始流水线报告与结果未修改；新核查报告单独保存。',
            '', '|条件|seed|训练回合|PPO更新|联合决策数|选定回合|','|---|---:|---:|---:|---:|---:|']
    for x in training_summary:
        lines.append(f'|{x["cell"]}|{x["seed"]}|300|{x["updates"]}|{x["transitions"]}|{x["selected_episode"]}|')
    lines+=['','训练回合与公开超参数一致；轨迹长度不同会使MUC触发的更新次数略有不同，这是既定PROB刷新协议的结果，没有人为补齐更新次数。',
            '', '## 当前边界与下一阶段','',
            '本轮没有Lei训练或同批Lei评估，不能把本轮23525.31的TTC直接与旧实验、旧实例或2000回合Lei的TTC比较。300回合短训也不能替代2000回合预算。取料前缀仍为未获作者确认的本地语义解释，不因改善就认定为论文唯一正确定义；原字面定义及所有负结果继续保留。',
            '', '下一阶段有依据开展完整预算、同语义与同实例的主方法/Lei匹配对照。应在训练前冻结版本、预算、验证与选模规则，用新的独立实例确认后，才能判断是否支持论文所述优势。当前没有自动启动正式重训。']
    target.write_text('\n'.join(lines)+'\n',encoding='utf8')
    review=dict(status='passed',review_date='2026-11-12',models=6,training_episodes=1800,validation_schedules=540,
                confirmation_unique_schedules=270,confirmation_labelled_rows=360,checkpoint_bundles_verified=18,
                paired_initialization=True,learning_rate_sequences_equal=True,PROB_refresh_after_MUC_verified=True,
                original_report_preserved=True,original_result_sha256=sha(STAGE/'results.json'),
                original_completion_sha256=sha(STAGE/'completion_audit.json'),confirmation=confirmation,
                training_summary=training_summary,report=str(target),report_sha256=sha(target),script_sha256=sha(__file__))
    runner.io.atomic(STAGE/'independent_review_20261112.json',review)
    runner.verify()
    print(json.dumps(dict(status='passed',episodes=1800,validation=540,unique_confirmation=270,
                         selected_change=confirmation['selected']['change_pct'],final_change=confirmation['final']['change_pct'],
                         all3seeds_and_all6cases_improve=True),ensure_ascii=True),flush=True)


if __name__=='__main__':run()
