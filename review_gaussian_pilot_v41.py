"""Independent complete-case verification of the frozen six-model pilot."""
import json
import math
import shutil
import statistics as st
from pathlib import Path

import gaussian_pilot_v41 as c


def close(a,b):assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-8),(a,b)


def aggregate(rows):
    baseline=st.mean(r['baseline_TTC'] for r in rows);candidate=st.mean(r['candidate_TTC'] for r in rows)
    return dict(pairs=len(rows),baseline_mean_TTC=baseline,candidate_mean_TTC=candidate,
        TTC_change_pct=100*(candidate/baseline-1),wins=sum(r['TTC_delta']<-1e-7 for r in rows),
        losses=sum(r['TTC_delta']>1e-7 for r in rows),mean_reward_delta=st.mean(r['reward_delta'] for r in rows))


def compare(actual,expected):
    if isinstance(expected,dict):
        assert actual.keys()==expected.keys()
        for key in expected:compare(actual[key],expected[key])
    elif isinstance(expected,(int,float)) and not isinstance(expected,bool):close(actual,expected)
    else:assert actual==expected,(actual,expected)


def main():
    plan=c.verify();assert c.read(c.STAGE/'queue.json')['status']=='complete'
    summary=c.read(c.STAGE/'summary.json');lock=c.read(c.STAGE/'test_lock.json')
    assert lock['locked_before_test_outcomes'] and lock['plan_sha256']==c.sha(c.STAGE/'plan.json')
    for name in ('policy_checks.json','formal_prefix_gate.json','seed410_initial_pair_check.json'):
        assert c.read(c.STAGE/'preflight'/name)['status']=='passed'
    fingerprints={};validation_fingerprints={};training_rows=validation_rows=training_updates=checkpoint_files=0;max_logp=0.;files={};test={};init={};update_counts={}
    for seed in c.SEEDS:
        for arm in c.ARMS:
            dest=c.folder(arm,seed);progress=c.read(dest/'progress.json');protocol=c.read(dest/'protocol.json')
            assert progress['status']=='complete' and progress['episode']==progress['committed_episode']==300
            assert protocol['plan_sha256']==c.sha(c.STAGE/'plan.json') and protocol['sigma']==protocol['MS']==1.
            assert protocol['AGV_residual']=='off' and protocol['machine_residual']=='on'
            init[(arm,seed)]=protocol['initial_signatures']
            history=c.previous.lines(dest/'history.jsonl');assert [r['episode'] for r in history]==list(range(1,301))
            assert all(r['done'] and math.isfinite(r['ttc']) and r['ttc']>=0 for r in history)
            training_rows+=len(history)
            updates=c.previous.lines(dest/'updates.jsonl');assert len(updates)==progress['updates']
            assert [r['update'] for r in updates]==list(range(1,len(updates)+1))
            for r in updates:
                error=r['machine_density_check']['max_logp_error'];assert 0<=error<=1e-4;max_logp=max(max_logp,error)
                assert all(math.isfinite(v) for role in r['metrics'].values() for v in role.values())
            training_updates+=len(updates);update_counts[f'{arm}/{seed}']=len(updates)
            validation=c.previous.lines(dest/'validation.jsonl');assert [r['episode'] for r in validation]==[100,200,300]
            refs=[]
            for v in validation:
                assert len(v['rows'])==12
                expected_keys={(ci,instance) for ci in range(6) for instance in c.VALIDATION}
                assert {(r['case_index'],r['seed']) for r in v['rows']}==expected_keys
                assert all(r['done'] and math.isfinite(r['ttc']) for r in v['rows'])
                for row in v['rows']:validation_fingerprints.setdefault((row['case_index'],row['seed']),set()).add(row['workload_fingerprint'])
                close(v['mean_ttc'],st.mean(r['ttc'] for r in v['rows']))
                cp=dest/v['checkpoint']['path'];assert c.sha(cp/'checkpoint_manifest.json')==v['checkpoint']['manifest_sha256']
                for name,digest in c.read(cp/'checkpoint_manifest.json')['files'].items():
                    assert c.sha(cp/name)==digest;files[(cp/name).relative_to(c.STAGE).as_posix()]=digest;checkpoint_files+=1
                refs.append(v['checkpoint']);validation_rows+=12
            eligible=[r for r in refs if r['episode'] in (200,300)]
            selected=min(eligible,key=lambda r:(r['mean_ttc'],r['episode']));final=next(r for r in refs if r['episode']==300)
            assert c.read(dest/'selection.json')['refs']==dict(selected=selected,final=final)
            for label,ref in (('selected',selected),('final',final)):
                assert lock['models'][f'{arm}/{seed}/{label}']==dict(checkpoint=str(dest/ref['path']),ref=ref)
                path=dest/f'test_{label}.json';r=c.read(path)
                assert r['status']=='complete' and r['arm']==arm and r['seed']==seed and r['label']==label
                assert r['checkpoint']==lock['models'][f'{arm}/{seed}/{label}']
                assert r['plan_sha256']==c.sha(c.STAGE/'plan.json')
                expected={(ci,instance) for ci in range(6) for instance in c.TEST}
                assert len(r['rows'])==30 and {(x['case_index'],x['seed']) for x in r['rows']}==expected
                for row in r['rows']:
                    assert row['done'] and row['ttc']>=0 and math.isfinite(row['ttc']) and math.isfinite(row['reward'])
                    assert row['case']==plan['cases'][row['case_index']]
                    fingerprints.setdefault((row['case_index'],row['seed']),set()).add(row['workload_fingerprint'])
                close(r['mean_ttc'],st.mean(x['ttc'] for x in r['rows']))
                test[(arm,seed,label)]=r
                files[path.relative_to(c.STAGE).as_posix()]=c.sha(path)
            if selected==final:assert test[(arm,seed,'selected')]['rows']==test[(arm,seed,'final')]['rows']
            for name in ('protocol.json','history.jsonl','updates.jsonl','validation.jsonl','selection.json'):
                path=dest/name;files[path.relative_to(c.STAGE).as_posix()]=c.sha(path)
        assert init[('baseline',seed)]==init[('gaussian_joint',seed)]
    assert training_rows==1800 and validation_rows==216 and all(len(x)==1 for x in fingerprints.values())
    assert all(len(x)==1 for x in validation_fingerprints.values())
    recalculated={}
    for label in ('selected','final'):
        pairs=[]
        for seed in c.SEEDS:
            baseline={(r['case_index'],r['seed']):r for r in test[('baseline',seed,label)]['rows']}
            candidate={(r['case_index'],r['seed']):r for r in test[('gaussian_joint',seed,label)]['rows']}
            for key,b in baseline.items():
                a=candidate[key]
                pairs.append(dict(training_seed=seed,case_index=key[0],instance=key[1],baseline_TTC=b['ttc'],candidate_TTC=a['ttc'],reward_delta=a['reward']-b['reward'],TTC_delta=a['ttc']-b['ttc']))
        result=dict(all=aggregate(pairs),by_seed={str(seed):aggregate([r for r in pairs if r['training_seed']==seed]) for seed in c.SEEDS},
            by_case={str(ci):aggregate([r for r in pairs if r['case_index']==ci]) for ci in range(6)})
        changes=[r['TTC_change_pct'] for r in result['by_seed'].values()]
        result['gate']=dict(mean_improvement=result['all']['TTC_change_pct']<=-3.,two_seeds=sum(x<0 for x in changes)>=2,worst_seed=max(changes)<=2.)
        result['gate_passed']=all(result['gate'].values())
        compare(result,summary['comparison'][label]);assert len(pairs)==90
        assert pairs==summary['pairs'][label]
        recalculated[label]=result
    assert summary['full_training_eligible']==all(r['gate_passed'] for r in recalculated.values())
    for rel,digest in c.read(c.STAGE/'result_manifest.json')['files'].items():assert c.sha(c.STAGE/rel)==digest
    review=dict(status='verified_complete',plan_sha256=c.sha(c.STAGE/'plan.json'),test_lock_sha256=c.sha(c.STAGE/'test_lock.json'),
        training_models=6,training_episodes=1800,complete_validation_rows=216,complete_logical_test_rows=360,
        checkpoint_files_verified=checkpoint_files,training_MUC_updates=training_updates,update_counts=update_counts,
        max_training_behavior_logp_error=max_logp,paired_initial_networks_equal=True,selection_rule_verified=True,
        all6_cases_all5_new_instances_all3_training_seeds_verified=True,all_test_workload_fingerprints_match=True,
        all_validation_workload_fingerprints_match=True,
        raw_metric_aggregation_and_preregistered_gates_match=True,original_sources_and_checkpoints_frozen=True,
        per_episode_physics_reward_and_independent_TTC_gates='invoked by frozen checked_episode; not independently rerun in this read-only review',
        full_training_eligible=summary['full_training_eligible'],formal_models_replaced=False,extra_training_episodes=0)
    c.atomic(c.STAGE/'completion_review.json',review)
    c.atomic(c.STAGE/'completion_review_manifest.json',dict(files=files))
    passed=review['full_training_eligible']
    text=['# Gaussian机器规则配对短训结果复核（v41，2026-11-20）','',
        '六个新初始化模型已全部完成300回合，共1800回合；固定验证216条、全部新实例测试360条逻辑结果（selected/final两种口径）已齐全并复核。选模只使用预登记验证集，测试前锁定全部模型，所有seed、六工况和五个新实例均保留。', '',
        '| 口径 | 原候选平均TTC | Gaussian联合策略平均TTC | 变化（负值较好） | 配对胜/负/平 | 通过门槛 |','|---|---:|---:|---:|---|---|']
    for label,r in recalculated.items():
        g=r['all'];text.append(f'|{label}|{g["baseline_mean_TTC"]:.2f}|{g["candidate_mean_TTC"]:.2f}|{g["TTC_change_pct"]:+.3f}%|{g["wins"]}/{g["losses"]}/{g["pairs"]-g["wins"]-g["losses"]}|{r["gate_passed"]}|')
    text+=['','## 三个训练seed','','| 口径 | seed | TTC变化 | 配对胜率 |','|---|---|---:|---:|']
    for label,r in recalculated.items():
        for seed,g in r['by_seed'].items():text.append(f'|{label}|{seed}|{g["TTC_change_pct"]:+.3f}%|{g["wins"]}/{g["pairs"]}|')
    text+=['','## 六种故障工况','','| 口径 | Jnew | Ag | TTC变化 | 配对胜率 |','|---|---:|---:|---:|---:|']
    for label,r in recalculated.items():
        for ci,g in r['by_case'].items():
            case=plan['cases'][int(ci)];text.append(f'|{label}|{case["jnew"]}|{case["Ag"]}|{g["TTC_change_pct"]:+.3f}%|{g["wins"]}/{g["pairs"]}|')
    text+=['','## 门槛与后续决定','',
        '预登记门槛：均值TTC至少下降3%，至少2/3训练seed改善，最差seed退化不超过2%；selected与final都须通过。','',
        ('两种口径通过门槛，具备后续完整训练的依据；本试验不自动追加回合。' if passed else
         '本候选未通过预登记门槛，不进入完整重训，也不追加回合或替换训练seed。'),'',
        '这是机器采样与联合概率学习一起改变的改进候选，与300回合原候选进行配对比较；不是作者原版完整实现，也没有新增同预算Lei对照，不能据此宣称主方法超过Lei。正式复现模型与旧对比结果未替换。','',
        '两组保留机器残差、共同关闭AGV残差，状态/奖励/MS1/sigma1及原MUC协议保持固定。相同预算指每模型300回合；MUC按各自轨迹累积，更新轮数可以不同。初始网络参数逐seed匹配，所有历史训练概率重算误差不超过1e-4。','',
        f'只读复核中最大训练logp误差为{max_logp:.3g}。每个模型保留完整300条训练记录、100/200/300固定验证、预登记200/300选模与末300模型。模型与测试实例指纹、原始聚合和门槛判定均通过。','',
        '为完成测试，后段执行采用最多两个独立评估进程；原等待控制器临时暂停、其已运行评估被接管，之后恢复原控制器进行缓存核对与原汇总。该执行调整没有更改检查点、实例、方法、选模或增加训练回合。','',
        '完整数值与每实例结果见实验目录summary.json；复核清单为completion_review_manifest.json，复核收据为completion_review.json。90个配对结果不是90次独立训练，selected/final可能使用同一个检查点。']
    report=c.ROOT.parent/'output/Gaussian机器规则配对短训结果复核-v41-2026-11-20.md'
    report.write_text('\n'.join(text)+'\n',encoding='utf8')
    (c.STAGE/'research/findings.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    (c.STAGE/'research/research-state.yaml').write_text(f'phase: verified_complete\ntraining_episodes: 1800\nfull_training_eligible: {str(passed).lower()}\nautomatic_extra_training: false\ncompletion_review: ../completion_review.json\n',encoding='utf8')
    with (c.STAGE/'research/research-log.md').open('a',encoding='utf8') as stream:
        stream.write('\nCompleted read-only full review: all6 models/1800 episodes,216 validation rows,360 logical test rows; paired initialization, selected/final locks, all-case workload fingerprints, complete aggregation and original gates verified. No extra training or formal model replacement.\n')
    target=c.STAGE/'review_source';target.mkdir(exist_ok=True)
    for name in ('complete_gaussian_test_v41.py','review_gaussian_pilot_v41.py'):shutil.copyfile(c.ROOT/name,target/name)
    c.atomic(c.STAGE/'review_source_manifest.json',dict(files={str(path.relative_to(c.STAGE)):c.sha(path) for path in target.iterdir()}))
    print(json.dumps(dict(review=review,comparison=recalculated,report=str(report)),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
