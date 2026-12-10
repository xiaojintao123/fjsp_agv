"""All-arm descriptive diagnosis; mixed checkpoint statistics are never promoted."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import statistics as st

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/fault_norm_agv_20261104'
REPORT=ROOT.parent/'output/故障归一化与AGV协同诊断-v12-2026-11-04.md'


def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
def pct(a,b):return (a/b-1)*100


def main():
    plan=read(STAGE/'plan.json');assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    data={};fingerprints={}
    for arm in plan['arms']:
        result=read(STAGE/'evaluation'/arm/'results.json');rows=result['rows']
        assert result['status']=='complete' and len(rows)==30
        assert all(r['done'] and r['frozen_normalizers'] and r['original_instance_preserved']
            and r['accounting']['ttc_partition_verified'] and r['accounting']['resource_partitions_verified'] for r in rows)
        for row in rows:
            key=(row['case_index'],row['seed'])
            assert key not in fingerprints or fingerprints[key]==row['workload_fingerprint']
            fingerprints[key]=row['workload_fingerprint']
            assert math.isclose(sum(row['accounting']['overdue_cost_by_state'].values()),row['ttc'],rel_tol=1e-9,abs_tol=1e-5)
        means={}
        for level in (None,.025,.05):
            subset=rows if level is None else [r for r in rows if r['case']['Ag']==level]
            resources=sorted(set().union(*(r['accounting']['resource_minutes'].keys() for r in subset)))
            states=sorted(set().union(*(r['accounting']['overdue_cost_by_state'].keys() for r in subset)))
            means[str(level)]=dict(ttc=st.mean(r['ttc'] for r in subset),
                resource_minutes={k:st.mean(r['accounting']['resource_minutes'].get(k,0.) for r in subset) for k in resources},
                job_state_minutes={k:st.mean(r['accounting']['job_state_minutes'].get(k,0.) for r in subset) for k in states},
                overdue_cost_by_state={k:st.mean(r['accounting']['overdue_cost_by_state'].get(k,0.) for r in subset) for k in states},
                lost_processing_minutes=st.mean(r['accounting']['lost_processing_minutes'] for r in subset),
                failures=st.mean(r['failures'] for r in subset))
        probes={role:dict(total=sum(r['same_state_normalizer_probes'].get(role+'_probed',0) for r in rows),
                         changed=sum(r['same_state_normalizer_probes'].get(role+'_changed',0) for r in rows))
                for role in ('task','machine')}
        norms={}
        for role in ('task','machine','agv'):
            sampled=sum(r['normalization'][role]['active_samples'] for r in rows)
            dim=len(rows[0]['normalization'][role]['max_abs_z_by_feature'])
            norms[role]=dict(active_samples=sampled,inactive_samples=sum(r['normalization'][role]['inactive_samples'] for r in rows),
                active_clip_fraction=sum(r['normalization'][role]['active_clipped_values'] for r in rows)/max(1,sampled*dim),
                used_by_policy=rows[0]['normalization'][role]['used_by_policy'])
        data[arm]=dict(means=means,probes=probes,normalization=norms)
    reference=data['tbest_mbest_learned']['means'];effects={}
    for agv in ('learned','scta'):
        get=lambda t,m:data[f't{t}_m{m}_{agv}']['means']['None']['ttc']
        y00,y10,y01,y11=get('best','best'),get('late','best'),get('best','late'),get('late','late')
        effects[agv]=dict(task_norm_effect_ttc=((y10-y00)+(y11-y01))/2,
            machine_norm_effect_ttc=((y01-y00)+(y11-y10))/2,
            task_machine_interaction_ttc=y11-y10-y01+y00)
    agv_effects={f't{t}_m{m}':pct(data[f't{t}_m{m}_scta']['means']['None']['ttc'],
                              data[f't{t}_m{m}_learned']['means']['None']['ttc'])
                 for t in ('best','late') for m in ('best','late')}
    audit=read(STAGE/'source_audit.json')
    total_machine_changes=sum(x['probes']['machine']['changed'] for x in data.values())
    inactive_samples=sum(x['normalization']['machine']['inactive_samples'] for x in data.values())
    supported=(audit['inactive_machine_observation_updates_rms'] and total_machine_changes>0 and inactive_samples>0)
    diagnosis=dict(status='complete',arms=data,normalizer_effects=effects,agv_effects_pct=agv_effects,
        active_only_rms_screen_supported=supported,
        support=dict(inactive_updates_verified=audit['inactive_machine_observation_updates_rms'],
                     inactive_observations=inactive_samples,same_state_machine_choice_changes=total_machine_changes),
        source_audit=audit,training_episodes_added=0,formal_retraining_started=False,
        mixed_normalizers_are_diagnostic_only=True,
        cause_status='normalizer sensitivity and observation-population behavior measured; causal performance effect requires the paired short screen')
    write(STAGE/'diagnosis.json',diagnosis)
    lines=['# 故障归一化与AGV协同诊断（v12）','',
        '固定原v8故障seed50最佳（第100回合）的三个网络；任务与机器归一化分别使用100/2000回合统计，AGV使用原学习策略或SCTA，共8组×6工况×5验证实例=240次完整排程。AGV归一化始终保持最佳快照，原并列规则first、MS=1、sigma=1、状态和奖励均固定。v11仅并列处理方案保留为后续训练候选。','',
        '所有混合归一化快照只作反事实诊断，不把其中最低TTC直接升级为正式模型。模型选择或修复不使用既有最终测试集。','',
        '## 完整8组结果','', '|任务统计|机器统计|AGV|平均TTC|相对原模型|轻故障变化|重故障变化|', '|---|---|---|---:|---:|---:|---:|']
    for arm,cfg in plan['arms'].items():
        x=data[arm]['means']
        lines.append(f'|{cfg["task_norm"]}|{cfg["machine_norm"]}|{cfg["agv"]}|{x["None"]["ttc"]:.2f}|{pct(x["None"]["ttc"],reference["None"]["ttc"]):+.2f}%|{pct(x["0.025"]["ttc"],reference["0.025"]["ttc"]):+.2f}%|{pct(x["0.05"]["ttc"],reference["0.05"]["ttc"]):+.2f}%|')
    lines+=['','## 等待与资源分解','',
        '工件时间按加工、维修阻塞、机器排队、等待物流服务、载货运输互斥分区；逐工件时间和等于其完工周期。维修阻塞包括当前所需机器类型全部故障造成的等待。等待物流服务包括等待派工、等车及空车前来取料。AGV等料及机器空闲按资源分钟另列，存在并发，不能与工件分钟相加。','',
        '|组别|工件维修阻塞|工件机器排队|工件等待物流|AGV等料|可用机器空闲|中断损失加工|','|---|---:|---:|---:|---:|---:|---:|']
    for arm in plan['arms']:
        x=data[arm]['means']['None'];j=x['job_state_minutes'];r=x['resource_minutes']
        lines.append(f'|{arm}|{j.get("repair_wait",0):.2f}|{j.get("machine_queue",0):.2f}|{j.get("logistics_wait",0):.2f}|{r.get("agv_material_wait",0):.2f}|{r.get("machine_available_idle",0):.2f}|{x["lost_processing_minutes"]:.2f}|')
    lines+=['','拖期成本按各工件逾期期间的状态积分，并逐项还原TTC；这是拖期发生阶段的记账分解，不等同于该阶段造成拖期的因果份额。完整轻/重故障时间分项、每工件明细及事件轨迹保留在diagnosis.json和各排程文件。','',
        '## 归一化观测与同状态探测','',
        '在实际决策的每20次任务/机器动作上，以同一原始状态和同一候选分别计算100/2000回合统计下的选择；不推进仿真、不改变执行动作。仅报告有效动作样本的裁剪率，机器非活动样本单独统计。','',
        f'源代码与独立夹具确认：不分配机器的成品运输仍更新机器RMS，count增量为{audit["inactive_observation_count_delta"]}。固定网络评估观测到{inactive_samples}条非活动机器状态；同状态机器探测中，两统计快照改变选择{total_machine_changes}次。','',
        '该行为是已确认的实现选择；是否影响训练性能，须由按有效机器动作更新统计的配对短程对照确认，不直接认定为论文错误。','',
        '## 后续流程验证','']
    if supported:
        lines.append('触发预先登记的局部流程候选：只在机器动作有效时更新机器RMS。保持特征定义、网络宽度、奖励、MS=1、sigma=1、并列处理和其他训练设置；每个检查点携带其自身一致的归一化统计。新增两个128回合模型（seed81/82），复用v11仅并列处理作为同预算对照。')
    else:lines.append('未同时满足非活动统计更新和同状态机器选择敏感性的预设证据条件，不自动补训此候选；需要继续解释对照结果后再确定流程改动。')
    flow_path=STAGE/'training_flow_screen/optimization_gate.json'
    if flow_path.exists():
        flow=read(flow_path);s=flow['screen']
        lines += ['',f'短程流程候选相对仅并列处理：{s["incremental_change_pct"]:+.2f}%；相对原算法基准：{s["original_baseline_change_pct"]:+.2f}%。短程晋级：{s["screen_passed"]}。新实例/额外seed确认：{flow["improvement_confirmed"]}。']
        if flow['fresh_confirmation']:
            lines.append(f'额外seed83与67000–67004新实例确认总体变化：{flow["fresh_confirmation"]["change_pct"]:+.2f}%。')
    lines += ['', '正式2000回合重训未启动。通过本轮局部流程验证后，仍需其他场景回归和同预算独立比较；最终测试99001–99020未用于修复选择。', '']
    REPORT.write_text('\n'.join(lines),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.parse_args();main()
