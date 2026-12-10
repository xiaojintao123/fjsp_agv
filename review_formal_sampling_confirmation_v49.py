"""Isolated policy readbacks and independent aggregation of all locked results."""
import json
import statistics as st
import subprocess
import formal_sampling_confirmation_v49 as c


def main():
    c.verify();c.prior.verify()
    audits=[(['audit','--method',m,'--seed',str(s)],f'audit_{m}_{s}',c.STAGE/'audits'/f'{m}_{s}.json') for m in ['main','Lei'] for s in c.SEEDS]
    c.pool(audits,'independent_action_and_checkpoint_review')
    summary=c.read(c.STAGE/'summary.json')
    rows=[c.read(p) for p in (c.STAGE/'results').glob('*/*/seed_*/c*_i*_r*.json')]
    assert len(rows)==594 and len(summary['raw_result_hashes'])==594
    attempts=0
    for method,arms in [('main',c.ARMS),('Lei',['native'])]:
        for arm in arms:
            for seed in c.SEEDS:
                folder=c.dest(method,arm,seed)
                aa=[json.loads(s) for s in (folder/'attempts.jsonl').read_text(encoding='utf8').splitlines() if s.strip()]
                expected=19 if method=='Lei' or arm=='mean' else 54
                assert len(aa)==expected;attempts+=len(aa)
                assert len({(a['case_index'],a['instance'],a['rep']) for a in aa})==expected
    assert attempts==600
    for method in ['main','Lei']:
        for seed in c.SEEDS:
            arm='mean' if method=='main' else 'native'
            ref=c.read(c.read(c.STAGE/'plan.json')['models'][f'{method}/{seed}']['regression'])
            reg=c.read(c.dest(method,arm,seed)/'regression.json')
            assert reg['status']=='passed'
            assert reg['row']['ttc']==ref['ttc'] and reg['row']['reward']==ref['reward_total']
            assert reg['row']['workload_fingerprint']==ref['workload_fingerprint']
    for row in rows:
        assert row['done'] and row['model_state_unchanged'] and row['global_rng_restored']
        assert abs(row['ttc']-row['independent_ttc'])<1e-7
        assert c.sha(c.STAGE/row['trace'])==row['trace_sha256']
    for path,d in summary['raw_result_hashes'].items():assert c.sha(c.STAGE/path)==d
    def pick(arm,seed=None,instance=None,stream=None):
        return [r for r in rows if (r['method']=='Lei' if arm=='Lei' else r['method']=='main' and r['arm']==arm)
            and (seed is None or r['seed']==seed) and (instance is None or r['instance']==instance)
            and (stream is None or r['rep']==stream)]
    def mean(arm,**kw):return st.mean(r['ttc'] for r in pick(arm,**kw))
    def pct(reference,**kw):return (mean('gaussian',**kw)/mean(reference,**kw)-1)*100
    for arm,value in summary['means'].items():assert abs(value-mean(arm))<1e-8
    for ref,comp in summary['comparisons'].items():
        assert abs(comp['change_pct']-pct(ref))<1e-10
        for seed in c.SEEDS:
            original=next(r for r in summary['per_seed'][ref] if r['seed']==seed)
            assert abs(original['change_pct']-pct(ref,seed=seed))<1e-10
    for ref in ['mean','zero_gaussian','uniform']:
        perseed=[pct(ref,seed=s) for s in c.SEEDS]
        gate=dict(improves3pct=pct(ref)<=-3,two_sources_improve=sum(x<0 for x in perseed)>=2,worst_source_le2pct=max(perseed)<=2)
        if ref=='mean':
            effects=[pct('mean',instance=i) for i in c.INSTANCES]
            # Baseline mean has one record per world, random arm has three; weight each uniformly.
            stream_effects=[(mean('gaussian',stream=r)/mean('mean')-1)*100 for r in [1,2,3]]
            gate.update(all_streams_improve=all(x<0 for x in stream_effects),two_worlds_improve=sum(x<0 for x in effects)>=2,worst_world_le2pct=max(effects)<=2)
            for i,value in zip(c.INSTANCES,effects):assert abs(next(r['change_pct'] for r in summary['per_world'] if r['instance']==i)-value)<1e-10
        assert gate==summary['gates'][ref]['checks']
        assert all(gate.values())==summary['gates'][ref]['passes']
    fingerprints={}
    for row in rows:
        key=row['case_index'],row['instance']
        fingerprints.setdefault(key,set()).add(row['workload_fingerprint'])
    assert len(fingerprints)==18 and all(len(x)==1 for x in fingerprints.values())
    auditrows=[c.read(c.STAGE/'audits'/f'{m}_{s}.json') for m in ['main','Lei'] for s in c.SEEDS]
    assert all(r['status']=='passed' for r in auditrows)
    assert sum(r['schedules'] for r in auditrows)==594
    result=dict(status='verified_complete',physical_schedule_attempts=600,new_instance_schedules=594,
        new_training_episodes=0,optimizer_steps=0,formal_models_replaced=False,all_fingerprints_paired=True,
        all_comparisons_source_world_stream_gates_recomputed=True,
        action_records_checked=sum(r['action_records'] for r in auditrows),source_actor_checks=sum(r['source_actor_checks'] for r in auditrows),
        isolated_method_reviews=6,summary_sha256=c.sha(c.STAGE/'summary.json'),source_sha256=c.sha(__file__))
    c.atomic(c.STAGE/'independent_review.json',result)
    appendix=f'''\n## 独立复核收据\n\n全部600条排程尝试与594条新实例结果、6条历史回归数量一致，无重复实例/流替换。主方法与Lei分别在隔离进程只读核对，避免导入图相互影响；检查{result['action_records_checked']}条机器动作记录，从源checkpoint重算{result['source_actor_checks']}条状态输出。Gaussian和zero_gaussian逐次重放固定Generator的z并核对权重公式，uniform逐次重放随机候选下标，非uniform选择由独立硬MinMax/PDR并列公式重算。\n\n模型/源文件与数据hash、全部物理完工TTC、18个工况实例指纹、总体/来源/实例/动作流汇总和预定门槛重新计算通过。原模型与旧结果保持不变。完整收据在independent_review.json与audits/。\n'''
    with c.REPORT.open('a',encoding='utf8') as f:f.write(appendix)
    (c.STAGE/'final_report.md').write_bytes(c.REPORT.read_bytes())
    (c.STAGE/'research/findings.md').write_bytes(c.REPORT.read_bytes())
    (c.STAGE/'research/research-state.yaml').write_text('phase: verified_complete\nnew_training_episodes: 0\nphysical_schedules: 600\n',encoding='utf8')
    with (c.STAGE/'research/research-log.md').open('a',encoding='utf8') as f:f.write('\nCompleted all600 schedules,all controls and isolated independent action/TTC/gate review. No training/model/stream selection.\n')
    c.atomic(c.STAGE/'queue.json',dict(status='verified_complete',report=str(c.REPORT)))
    c.verify();c.prior.verify()
    manifest={str(p.relative_to(c.STAGE)).replace('\\','/'):c.sha(p) for p in sorted(c.STAGE.rglob('*')) if p.is_file() and '.git' not in p.relative_to(c.STAGE).parts and p.name not in ['manifest.json','completion_review.json']}
    c.atomic(c.STAGE/'manifest.json',dict(files=manifest,report_sha256=c.sha(c.REPORT)))
    c.atomic(c.STAGE/'completion_review.json',dict(status='verified_complete',physical_schedules=600,new_training_episodes=0,optimizer_steps=0,
        formal_models_replaced=False,plan_sha256=c.sha(c.STAGE/'plan.json'),manifest_sha256=c.sha(c.STAGE/'manifest.json'),report_sha256=c.sha(c.REPORT),independent_review_sha256=c.sha(c.STAGE/'independent_review.json')))
    paths=[str(p.relative_to(c.STAGE)) for p in c.STAGE.rglob('*') if p.is_file() and '.git' not in p.relative_to(c.STAGE).parts and p.suffix in ['.py','.json','.jsonl','.md','.yaml']]
    subprocess.run(['git','-C',str(c.STAGE),'add','--',*paths],check=True)
    subprocess.run(['git','-C',str(c.STAGE),'commit','--quiet','-m','research(results): independently reviewed machine-sampling confirmation'],check=True)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
