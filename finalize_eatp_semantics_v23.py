"""Independent completion audit and time-accounting summary for v23."""
from pathlib import Path
import itertools
import math
import statistics as st

import eatp_semantics_v23 as study

plan=study.verify(True)
stage=study.STAGE
result=study.read(stage/'results.json')
audit=study.read(stage/'completion_audit.json')
assert audit['status']=='passed' and result['new_training_episodes']==0
expected=set(itertools.product(plan['methods'],plan['training_seeds'],plan['instance_seeds'],range(6),plan['semantics']))
rows={}
for path in (stage/'evaluation').glob('*/seed_*/*/case_*.json'):
    r=study.read(path)
    key=(r['method'],r['training_seed'],r['instance_seed'],r['case_index'],r['semantic'])
    assert key in expected and key not in rows
    assert r['case']==plan['cases'][r['case_index']]
    assert r['plan_sha256']==study.sha(stage/'plan.json')
    assert r['model']==plan['models'][f'{r["method"]}/{r["training_seed"]}/selected']
    assert r['done'] and r['new_training_episodes']==0 and r['optimizer_steps']==0
    assert r['model_parameters_unchanged'] and r['normalizers_unchanged']
    assert r['all_EATP_channels_synchronized'] and math.isfinite(r['ttc'])
    assert math.isclose(r['ttc'],r['independent_ttc'],rel_tol=0,abs_tol=1e-7)
    assert math.isclose(sum(r['accounting']['overdue_cost_by_state'].values()),r['ttc'],rel_tol=1e-9,abs_tol=1e-5)
    assert math.isclose(r['machine_idle'],r['accounting']['resource_minutes']['machine_available_idle'],rel_tol=1e-9,abs_tol=1e-5)
    channels=r['semantic_channel_checks']
    for role in ('task','machine','agv'):
        assert channels[f'{role}_raw_checks']>0
    if r['method']=='Lei':assert channels['high_raw_checks']>0
    assert channels['task_candidate_SEAT_checks']==r['decisions']
    rows[key]=r
assert set(rows)==expected and len(rows)==216
for ci in range(6):
    for instance in plan['instance_seeds']:
        fingerprints={r['workload_fingerprint'] for r in rows.values() if r['case_index']==ci and r['instance_seed']==instance}
        assert len(fingerprints)==1
for method in plan['methods']:
    for semantic in plan['semantics']:
        mean=st.mean(r['ttc'] for r in rows.values() if r['method']==method and r['semantic']==semantic)
        assert math.isclose(mean,result['mean_ttc'][f'{method}/{semantic}'],rel_tol=1e-12)
for method in plan['methods']:
    for seed in plan['training_seeds']:
        preflight=study.read(stage/'preflight'/f'{method}_{seed}.json')
        assert preflight['status']=='passed' and preflight['golden_replay_exact']

groups={}
for method in plan['methods']:
    for semantic in plan['semantics']:
        rr=[r for r in rows.values() if r['method']==method and r['semantic']==semantic]
        groups[f'{method}/{semantic}']=dict(n=len(rr),mean_ttc=st.mean(r['ttc'] for r in rr),
             agv_material_wait=st.mean(r['accounting']['resource_minutes']['agv_material_wait'] for r in rr),
             machine_available_idle=st.mean(r['machine_idle'] for r in rr),
             overdue_logistics_wait=st.mean(r['accounting']['overdue_cost_by_state'].get('logistics_wait',0.) for r in rr),
             overdue_machine_queue=st.mean(r['accounting']['overdue_cost_by_state'].get('machine_queue',0.) for r in rr),
             selected_unready_rate=sum(r['semantic_channel_checks']['selected_unready'] for r in rr)/sum(r['decisions'] for r in rr))
primary=result['comparisons']['A/pickup_prefix']
independent_gate=(primary['TTC_change_pct']<=-3 and
                  all(x['TTC_change_pct']<0 for x in primary['per_instance_batch'].values()) and
                  sum(x['TTC_change_pct']<0 for x in primary['per_seed'].values())>=2 and
                  max(x['TTC_change_pct'] for x in primary['per_seed'].values())<=2 and
                  max(x['TTC_change_pct'] for x in primary['per_case'].values())<=5 and
                  primary['wins']>primary['n']/2)
assert independent_gate==result['prefix_short_training_nominated']
study.write(stage/'independent_checks.json',dict(status='passed',exact_expected_grid=True,rows=216,
            golden_replays=6,all_seeds_and_semantics_share_workload=True,
            TTC_and_overdue_partition_recomputed=True,model_bundles_verified=True,
            all_semantic_channels_checked=True,independent_nomination_gate=independent_gate,
            per_method_semantic_time_summary=groups,finalizer_sha256=study.sha(__file__)))

target=Path(audit['report'])
text=target.read_text(encoding='utf8')
if '## 本轮结论' not in text:
    current=result['comparisons']['A/current_forecast']
    header=f'''## 本轮结论

- 主方法取料前缀相对literal：TTC变化{primary['TTC_change_pct']:+.2f}%，配对{primary['wins']}胜/{primary['losses']}负/{primary['ties']}平。
- 主方法当前就绪预测相对literal：TTC变化{current['TTC_change_pct']:+.2f}%，配对{current['wins']}胜/{current['losses']}负/{current['ties']}平。
- 预登记的主要分支取料前缀短训提名：{'通过' if independent_gate else '未通过'}。本轮没有进行训练或覆盖原定义。

critic输入也同步改变并经检查，但固定模型的确定性决策不依赖critic数值；本轮不能测量新语义训练时的critic收益。所有模型使用原literal训练所得的归一化统计，故结果表示固定策略对输入语义的敏感性。新语义导致哪一方退化，都不能据此宣称原论文方法已经超过Lei。

'''
    first_blank=text.index('\n\n')+2
    text=text[:first_blank]+header+text[first_blank:]
if '## 时间分解与行为' not in text:
    text+='''
## 时间分解与行为

下列均值每格36次排程。AGV等料取完整资源时间积分，包含取消前已发生的等待，可能与仿真累计agv_wait_total的事件记账不同。拖期发生阶段积分之和与TTC一致；阶段变化属于描述性分解，不能视为独立组件的因果贡献。

|方法/语义|AGV等料（车分钟）|机器可用空闲（机分钟）|物流等待阶段拖期|机器排队阶段拖期|选中未就绪任务比例|
|---|---:|---:|---:|---:|---:|
'''
    for key,g in groups.items():
        text+=f'|{key}|{g["agv_material_wait"]:.2f}|{g["machine_available_idle"]:.2f}|{g["overdue_logistics_wait"]:.2f}|{g["overdue_machine_queue"]:.2f}|{g["selected_unready_rate"]:.2%}|\n'
    text+='\n独立审计重新核对216格覆盖、全部训练seed共享实例指纹、TTC与阶段积分、每个角色EATP字段与SEAT同步检查、6次原排程重放、模型文件哈希及提名门槛。详见independent_checks.json。\n'
target.write_text(text,encoding='utf8')
audit.update(report_sha256=study.sha(target),independent_checks='passed',finalizer_sha256=study.sha(__file__))
study.write(stage/'completion_audit.json',audit)
study.verify(True)
print('v23 independent audit passed; prefix nomination:',independent_gate,flush=True)
