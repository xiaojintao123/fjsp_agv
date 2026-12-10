"""Independent endpoint, actual-gate and physical-prefix readback."""
import gzip
import json
import statistics as st
import subprocess
import machine_sampling_gate_v50 as c


def trace(r):
    path=c.STAGE/r['trace'];assert c.sha(path)==r['trace_sha256']
    with gzip.open(path,'rt',encoding='utf8') as f:return json.load(f)


def prefix(a,b):
    common=['role','clock','input_sha256','value']
    machine_common=['state','critic_state','features','mask','mu','z','mean_choice','sampled_choice','mean_top']
    for j,(x,y) in enumerate(zip(a,b)):
        assert all(x[k]==y[k] for k in common),('prefix input mismatch',j,x['role'])
        if x['role']=='machine':assert all(x[k]==y[k] for k in machine_common)
        else:assert x['raw']==y['raw']
        if x['index']!=y['index']:
            assert x['role']=='machine'
            g=x['sampled_choice'];m=x['mean_choice'];assert g!=m
            inside=x['mean_top'][g]
            assert x['index']==(g if inside else m) and y['index']==(m if inside else g)
            return dict(first_difference_position=j,first_difference_role='machine',mean_tied_top=sum(x['mean_top'])>1,
                proposed_inside_mean_top=inside,complete_actions_equal=False)
    assert len(a)==len(b)
    return dict(first_difference_position=None,first_difference_role=None,complete_actions_equal=True)


def main():
    c.verify();c.prior.verify()
    jobs=[(['audit','--seed',str(s)],f'audit_{s}',c.STAGE/'audits'/f'seed_{s}.json') for s in c.SEEDS]
    c.pool(jobs,'independent_gate_and_checkpoint_audit')
    summary=c.read(c.STAGE/'summary.json');cache=c.cache_rows()
    assert len(cache)==270
    for ref in c.read(c.STAGE/'cache_lock.json')['rows']:
        assert c.sha(ref['path'])==ref['sha256'] and c.sha(ref['trace'])==ref['trace_sha256']
    new=[c.read(p) for a in ['inside','outside'] for s in c.SEEDS for p in c.dest(a,s).glob('c*_i*_r*.json')]
    assert len(new)==324
    attempts=0;regression_records=0
    for a in c.ARMS:
        for s in c.SEEDS:
            folder=c.dest(a,s)
            records=[json.loads(x) for x in (folder/'attempts.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
            expected=54 if a in ['inside','outside'] else 1
            assert len(records)==expected
            assert len({(x['case_index'],x['instance'],x['rep']) for x in records})==expected;attempts+=len(records)
            if a in ['mean','full']:
                reg=c.read(folder/'regression.json');assert reg['status']=='passed'
                original=next(r for r in cache if r['arm']==a and r['seed']==s and r['case_index']==0 and r['instance']==151101 and r['rep']==(0 if a=='mean' else 1))
                assert reg['row']['ttc']==original['ttc'] and reg['row']['reward']==original['reward']
                assert reg['row']['workload_fingerprint']==original['workload_fingerprint']
                regression_records+=reg['machine_records_exact']
    assert attempts==330
    look={(r['arm'],r['seed'],r['case_index'],r['instance'],r['rep']):r for r in cache+new};assert len(look)==594
    keys=[(s,ci,i) for s in c.SEEDS for ci in range(6) for i in c.INSTANCES]
    def avg(arm,kk=keys,stream=None):
        reps=[0] if arm in ['mean','Lei'] else ([stream] if stream else [1,2,3])
        return st.mean(st.mean(look[(arm,s,ci,i,r)]['ttc'] for r in reps) for s,ci,i in kk)
    for arm,value in summary['means'].items():assert abs(avg(arm)-value)<1e-8
    prefixes=[]
    for s,ci,i in keys:
        assert len({r['workload_fingerprint'] for r in look.values() if (r['seed'],r['case_index'],r['instance'])==(s,ci,i)})==1
        for rep in [1,2,3]:
            a=look[('inside',s,ci,i,rep)];b=look[('outside',s,ci,i,rep)]
            prefixes.append(dict(seed=s,case_index=ci,instance=i,stream=rep,**prefix(trace(a),trace(b))))
    assert len(prefixes)==162
    for r in new:assert r['done'] and r['model_state_unchanged'] and r['global_rng_restored'] and abs(r['ttc']-r['independent_ttc'])<1e-7
    for a in ['inside','outside','full']:
        aa=avg(a);bb=avg('mean');comp=summary['comparisons'][a]
        assert abs((aa/bb-1)*100-comp['change_vs_mean_pct'])<1e-10
        seed_changes=[(avg(a,[k for k in keys if k[0]==s])/avg('mean',[k for k in keys if k[0]==s])-1)*100 for s in c.SEEDS]
        world_changes=[(avg(a,[k for k in keys if k[2]==i])/avg('mean',[k for k in keys if k[2]==i])-1)*100 for i in c.INSTANCES]
        stream_changes=[(avg(a,stream=r)/bb-1)*100 for r in [1,2,3]]
        for s,val in zip(c.SEEDS,seed_changes):assert abs(next(x['change_vs_mean_pct'] for x in comp['per_seed'] if x['seed']==s)-val)<1e-10
        gate=dict(improves3pct=(aa/bb-1)*100<=-3,two_sources_improve=sum(x<0 for x in seed_changes)>=2,
            worst_source_le2pct=max(seed_changes)<=2,all_streams_improve=all(x<0 for x in stream_changes),
            two_worlds_improve=sum(x<0 for x in world_changes)>=2,worst_world_le2pct=max(world_changes)<=2)
        assert gate==comp['gate'] and all(gate.values())==comp['passes']
    b,i,o,f=[avg(a) for a in c.ARMS]
    direct=dict(inside_when_outside_off=i-b,inside_when_outside_on=f-o,outside_when_inside_off=o-b,outside_when_inside_on=f-i)
    for k,v in direct.items():assert abs(v-summary['factorial']['direct'][k])<1e-8
    pi=.5*((i-b)+(f-o));po=.5*((o-b)+(f-i));interaction=f-i-o+b
    assert abs(pi-summary['factorial']['phi_inside'])<1e-8 and abs(po-summary['factorial']['phi_outside'])<1e-8
    assert abs(interaction-summary['factorial']['interaction'])<1e-8 and abs(pi+po-(f-b))<1e-8
    for path,h in summary['new_result_hashes'].items():assert c.sha(c.STAGE/path)==h
    c.atomic(c.STAGE/'prefix_checks.json',dict(status='passed',pairs=prefixes))
    audits=[c.read(c.STAGE/'audits'/f'seed_{s}.json') for s in c.SEEDS]
    assert all(x['status']=='passed' and x['schedules']==108 for x in audits)
    result=dict(status='verified_complete',new_physical_schedule_attempts=330,new_intervention_schedules=324,cached_endpoints=270,
        new_training_episodes=0,optimizer_steps=0,formal_models_replaced=False,shared_prefix_pairs=162,
        physical_prefix_ignores_nonexecuted_debug_weight_differences=True,
        new_action_records_checked=sum(x['action_records'] for x in audits),source_actor_checks=sum(x['source_actor_checks'] for x in audits),
        exact_regression_machine_records=regression_records,all_gates_and_factorial_contrasts_recomputed=True,
        summary_sha256=c.sha(c.STAGE/'summary.json'),source_sha256=c.sha(__file__))
    c.atomic(c.STAGE/'independent_review.json',result)
    appendix=f'''\n## 独立复核\n\n330条新增尝试、324条新干预结果和270条缓存来源/hash完整；六条回归共{regression_records}条机器记录与旧控制逐项精确重现。独立过程重放{result['new_action_records_checked']}条新机器动作与每次Generator的z，从源模型重算{result['source_actor_checks']}条状态输出；独立公式核对原mean最高集合、mean/完整提案、接受开关、实际权重与执行选择。\n\n162个inside/outside配对的首次物理动作分歧全部验证，之前所有角色输入/执行、critic值及机器mu/z/提案/最高集合一致。两个门可能在动作相同的步骤返回不同的调试权重，因此物理前缀按执行下标比较，不把未改变执行的权重差异误判为状态分歧。全部首次差异只来自同输入的机器门控，记录在prefix_checks.json。\n\nTTC、实例指纹、来源/实例/动作流门槛、直接差值、交互和Shapley相加恒等式独立复算通过。原模型与源输入hash不变，新增训练/优化器步均为0。\n'''
    with c.REPORT.open('a',encoding='utf8') as fp:fp.write(appendix)
    (c.STAGE/'final_report.md').write_bytes(c.REPORT.read_bytes())
    (c.STAGE/'research/findings.md').write_bytes(c.REPORT.read_bytes())
    (c.STAGE/'research/research-state.yaml').write_text('phase: verified_complete\nnew_training_episodes: 0\nnew_physical_schedules: 330\n',encoding='utf8')
    with (c.STAGE/'research/research-log.md').open('a',encoding='utf8') as fp:fp.write('\nCompleted all330 new schedules; cached endpoints,gate behavior,physical prefixes and complete-policy contrasts independently reviewed.\n')
    c.atomic(c.STAGE/'queue.json',dict(status='verified_complete',report=str(c.REPORT)))
    c.verify();c.prior.verify()
    manifest={str(p.relative_to(c.STAGE)).replace('\\','/'):c.sha(p) for p in sorted(c.STAGE.rglob('*')) if p.is_file() and '.git' not in p.relative_to(c.STAGE).parts and p.name not in ['manifest.json','completion_review.json']}
    c.atomic(c.STAGE/'manifest.json',dict(files=manifest,report_sha256=c.sha(c.REPORT)))
    c.atomic(c.STAGE/'completion_review.json',dict(status='verified_complete',new_physical_schedules=330,cached_endpoints=270,
        new_training_episodes=0,optimizer_steps=0,formal_models_replaced=False,plan_sha256=c.sha(c.STAGE/'plan.json'),
        manifest_sha256=c.sha(c.STAGE/'manifest.json'),report_sha256=c.sha(c.REPORT),independent_review_sha256=c.sha(c.STAGE/'independent_review.json')))
    files=[str(p.relative_to(c.STAGE)) for p in c.STAGE.rglob('*') if p.is_file() and '.git' not in p.relative_to(c.STAGE).parts and p.suffix in ['.json','.jsonl','.py','.md','.yaml']]
    subprocess.run(['git','-C',str(c.STAGE),'add','--',*files],check=True)
    subprocess.run(['git','-C',str(c.STAGE),'commit','--quiet','-m','research(results): complete-policy gate factorial with independent readback'],check=True)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
