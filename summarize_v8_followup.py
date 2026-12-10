"""Evidence summary with separate completed, interpreted and pending experiments."""
from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
S=ROOT/'experiments/v8_followup_20261102'
OUT=ROOT.parent/'output'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def mean(rows,k):return float(np.mean([r[k] for r in rows]))

def main():
    raw=read(S/'diagnosis_results.json')['rows']
    h=read(S/'hybrid_results.json')['rows']+read(S/'hybrid_results_seed62002.json')['rows']
    fault={label:[x['result'] for x in raw if x['job']['group']=='breakdown' and x['job']['label']==label]
           for label in ['v7_best','v8_ep100','v8_ep1000','v8_ep2000']}
    fault['v8_ep100_MS_off']=[x['result'] for x in raw if x['job']['group']=='breakdown_ms']
    # Verify old formal TTC replay, not only the new diagnostics' internal sums.
    for label,stage in [('v7_best','reference_alignment_20261029'),('v8_ep100','paper_state_fix_20261030')]:
        original=read(ROOT/'experiments'/stage/'results/breakdown/results.json')
        for row in raw:
            job=row['job']
            if job['group']!='breakdown' or job.get('label')!=label:continue
            ci=original['cases'].index(job['case']);si=original['test_seeds'].index(job['instance_seed'])
            np.testing.assert_allclose(row['result']['ttc'],original['models']['50']['ttc'][ci][si],rtol=0,atol=1e-7)
    grouped={}
    for row in raw:
        if row['job']['group'].startswith('breakdown'):
            grouped.setdefault((json.dumps(row['job']['case'],sort_keys=True),row['job']['instance_seed']),[]).append(row['result'])
    for group in grouped.values():
        assert len({x['fingerprint'] for x in group})==1
        cutoff=min(x['makespan'] for x in group)
        events=[[(e['kind'],e['time'],e['machine']) for e in x['events'] if e['time']<cutoff] for x in group]
        assert all(e==events[0] for e in events)
    base=fault['v8_ep100'];hybrid={}
    for label in ['late_task','late_machine','late_agv','late_all_norm_only','late_all_actor_only']:
        a=[x['result'] for x in h if x['label']==label]
        assert len(a)==12
        for x in h:
            if x['label']!=label:continue
            target=[r for r in raw if r['job']['group']=='breakdown' and r['job']['label']=='v8_ep100' and r['job']['case']==x['case'] and r['job']['instance_seed']==x['seed']][0]['result']
            assert x['result']['fingerprint']==target['fingerprint']
        hybrid[label]=dict(mean_ttc=mean(a,'ttc'),change_pct=(mean(a,'ttc')/mean(base,'ttc')-1)*100)
    ms={v:[x['result'] for x in raw if x['job']['group']=='MS' and x['job']['variant']==v] for v in ('X','MS_off','tie_SCTM')}
    machine=ms['X'];total=sum(x['machine']['decisions'] for x in machine)
    stats={k:sum(x['machine'][k] for x in machine)/total for k in ('changed','strict_ties','changed_tied','two_candidates')}
    report=dict(status='complete',diagnostic_schedules=156,fault={k:{q:mean(v,q) for q in ['ttc','agv_wait','machine_idle','failures','interrupted','rescheduled']} for k,v in fault.items()},
        hybrid=hybrid,ms=dict(mean_ttc={k:mean(v,'ttc') for k,v in ms.items()},machine_decisions=total,
        proportions=stats,sctm_gain=float(np.mean([x['machine']['sctm_gain'] for x in machine])),
        sdpt_gain=float(np.mean([x['machine']['sdpt_gain'] for x in machine]))),
        formal_replay_matched=True,workload_and_failure_prefix_matched=True)
    drift=S/'policy_drift_results.json'
    if drift.exists():report['policy_drift']=read(drift)['summary'];report['diagnostic_schedules']+=6
    (S/'diagnosis_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    lines=['# v8 故障场景与MS调整退化诊断','',
        '日期：2026-11-02。冻结v8环境，不增加主模型训练回合，不按测试成绩选模型或改定义。',
        '', '结论：nominal的MS退化与负荷/运输加工时间的权衡及并列选择有关；故障模型后期退化主要随机器/AGV策略变化出现。当前证据不支持直接删除论文MS项，也未发现可据此确认的仿真或公式实现错误。',
        '', f'完成{report["diagnostic_schedules"]}个诊断排程。96个初始排程包括12个nominal实例×3解码条件、12个故障实例×4检查点及12个故障MS关闭条件；另做60个actor/归一化组件替换排程。',
        '', '## MS调整', '',
        '10模型×20实例完整消融仍为原已冻结结果，MS的总体mean SP为−6.4788%。本次预先固定种子50/54/59、每种子4实例，共12对，仅用于机制分析，不替代完整消融。',
        '', '| 条件 | 12实例平均TTC |','|---|---:|']
    for k,v in ms.items():lines.append(f'| {k} | {mean(v,"ttc"):.2f} |')
    lines += ['',f'完整解码轨迹上共{total}次机器选择；MS改变选择的比例为{stats["changed"]*100:.2f}%，最高分严格并列比例为{stats["strict_ties"]*100:.2f}%。',
        f'MS提高SCTM归一化优先级平均{report["ms"]["sctm_gain"]:.4f}，同时降低SDPT优先级{-report["ms"]["sdpt_gain"]:.4f}。SDPT包含运输与本机加工时间。',
        '在两个候选机器上，学习加权分经Min-Max成为0/1；SCTM同样为0/1。wMS=1时，两项意见相反就可能形成1比1并列，再由候选顺序决定。',
        '把严格并列统一改选SCTM更优机器，TTC反而恶化，表明并列的存在不等于已经找到应修复的代码错误。当前SCTM只计已有加工与排队负荷，不含新任务自身加工和取送约束，因此负荷更低不保证该工件更早完成。',
        '', '## 故障场景', '',
        '6工况×2固定实例，相同初始工件数据、相同故障/修复事件的公共时间前缀。v7最佳及v8第100回合的重放TTC逐项与原正式结果一致。',
        '', '| 检查点/条件 | 平均TTC | 车辆等待 | 机器空闲 | 故障数 | 重排数 |', '|---|---:|---:|---:|---:|---:|']
    for k,v in report['fault'].items():lines.append(f'| {k} | {v["ttc"]:.2f} | {v["agv_wait"]:.2f} | {v["machine_idle"]:.2f} | {v["failures"]:.2f} | {v["rescheduled"]:.2f} |')
    lines += ['', '关闭MS并未改善这组故障实例，因此不能把nominal的MS负结果当成故障退化的全部解释。',
        '', '以v8第100回合为基准，每次只换入第2000回合的一个actor及其对应归一化器；其余actor和归一化器保留。',
        '', '| 替换内容 | 平均TTC | 相对早期变化 |','|---|---:|---:|']
    for k,v in hybrid.items():lines.append(f'| {k} | {v["mean_ttc"]:.2f} | {v["change_pct"]:+.2f}% |')
    lines += ['', '仅换全部归一化器的影响很小，而机器、AGV的后期actor分别导致退化；全部后期actor配早期归一化器也退化，说明不能把主要原因归于归一化统计。各单项作用有相互影响，不能把百分比直接相加。',
        '这些干预支持“后期策略在所测故障实例上变差”，尚不足以判定特定PPO超参、状态列或优化缺陷是唯一训练根因；仅有一个故障训练种子，不能把v7/v8的差值全部归因SF5修复。保留验证选出的第100回合模型，不采用诊断测试替换最佳模型。']
    if drift.exists():
        lines += ['', '## 同状态下的探索分布', '', '对6条早期故障轨迹每20个决策抽样，在相同原始状态/候选上分别计算早期和后期actor，使用固定σ=1的128次局部Gaussian采样估计解码动作分布；局部RNG不改变原排程。',
            '', '| 角色 | 抽样状态 | 早期权重L2 | 后期权重L2 | 早期解码熵 | 后期解码熵 | 贪心选择变化比例 |','|---|---:|---:|---:|---:|---:|---:|']
        for role,v in report['policy_drift'].items():
            e=v['conditions']['early'];l=v['conditions']['late']
            lines.append(f'| {role} | {v["states"]} | {e["raw_l2"]:.3f} | {l["raw_l2"]:.3f} | {e["entropy"]:.3f} | {l["entropy"]:.3f} | {v["changed_fraction"]*100:.2f}% |')
        lines += ['', '解码熵是离散资源选择的经验熵，和原始Gaussian熵不同；该对照用于辨别固定噪声在权重尺度变化后的实际探索强度，不构成已证明的优化因果根因。']
    lines += ['', '## 后续处理', '', '保留论文固定MS=1和现有环境。优先通过独立训练种子与验证集复核后期机器/AGV策略退化，不把“关闭MS成绩更好”直接写成正式方法。',
        'Fig.5、Fig.9和30实例实时性测试使用原冻结模型；GP先复算补充材料公开表达式并显式说明终端编码。四类DRL必须分别核对其动作空间和更新算法后训练，不把四个名称作为同一模型的别名。']
    (OUT/'v8故障与MS退化诊断-2026-11-02.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for family,color in [('nominal','#24659d'),('breakdown','#bb4a34')]:
        p=ROOT/'experiments/paper_state_fix_20261030/results'/family/'seed_50/validation.jsonl'
        vals=[json.loads(x) for x in p.read_text().splitlines()]
        initial=vals[0]['mean_ttc'];axs[0].plot([v['episode'] for v in vals],[v['mean_ttc']/initial for v in vals],label=family,color=color)
    axs[0].set(xlabel='Training episode',ylabel='Validation TTC / ep100 TTC',title='Fixed validation, lower is better');axs[0].legend();axs[0].grid(alpha=.2)
    keys=['late_task','late_machine','late_agv','late_all_norm_only','late_all_actor_only'];values=[hybrid[k]['change_pct'] for k in keys]
    axs[1].barh(['Late task','Late machine','Late AGV','Late norms only','Late actors only'],values,color=['#bb4a34' if v>0 else '#24659d' for v in values]);axs[1].axvline(0,color='black',lw=.8)
    axs[1].set(xlabel='Mean TTC change vs ep100 (%)',title='12 paired fault instances; component interventions')
    fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(OUT/f'v8-breakdown-MS-diagnosis.{ext}',dpi=180)
    plt.close(fig)
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
