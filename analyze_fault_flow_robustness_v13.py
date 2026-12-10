"""Post-run paired uncertainty analysis; never changes the registered gate."""
from pathlib import Path
from itertools import product
from datetime import datetime,timezone,timedelta
import hashlib
import json
import math
import statistics as st

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/fault_norm_agv_20261104'
FLOW=STAGE/'training_flow_screen'
REPORT=ROOT.parent/'output/故障归一化与AGV协同诊断-v12-2026-11-04.md'


def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def compositions(n,k):
    for counts in product(range(n+1),repeat=k):
        if sum(counts)==n:
            yield counts,math.factorial(n)//math.prod(math.factorial(x) for x in counts)


def main():
    assert read(STAGE/'pipeline_status.json')['status']=='complete'
    for name,value in read(STAGE/'implementation_hashes.json').items():assert sha(ROOT/name)==value
    locks=read(FLOW/'confirmation_lock.json')['checkpoints']
    train_seeds=(81,82,83);instance_seeds=tuple(range(67000,67005))
    data={v:{} for v in ('control','fix')}
    for variant in data:
        for seed in train_seeds:
            record=read(FLOW/'confirmation'/f'{variant}_{seed}.json')
            assert record['status']=='complete' and len(record['rows'])==30
            lock=locks[f'{variant}/{seed}'];assert record['checkpoint']==lock
            folder=Path(lock['path']);assert sha(folder/'checkpoint_manifest.json')==lock['manifest_sha256']
            for name,value in read(folder/'checkpoint_manifest.json')['files'].items():assert sha(folder/name)==value
            rows={(r['case_index'],r['seed']):r for r in record['rows']};assert len(rows)==30
            assert all(r['done'] and r['original_instance_preserved'] and abs(r['ttc']-r['independent_ttc'])<=1e-7 for r in rows.values())
            data[variant][seed]=rows
    pairs=[]
    for seed in train_seeds:
        for key,before in data['control'][seed].items():
            after=data['fix'][seed][key];assert before['case']==after['case']
            pairs.append(dict(training_seed=seed,case_index=key[0],instance_seed=key[1],case=before['case'],
                control=before['ttc'],fix=after['ttc'],delta=after['ttc']-before['ttc']))
    summary={}
    for group,rows in [('all',pairs)]+[(f'case_{i}',[r for r in pairs if r['case_index']==i]) for i in range(6)]:
        a=st.mean(r['control'] for r in rows);b=st.mean(r['fix'] for r in rows)
        summary[group]=dict(n=len(rows),case=rows[0]['case'] if group!='all' else None,
            control_ttc=a,fix_ttc=b,change_pct=(b/a-1)*100,
            wins=sum(r['delta'] < -1e-7 for r in rows),losses=sum(r['delta'] > 1e-7 for r in rows),
            ties=sum(abs(r['delta'])<=1e-7 for r in rows))
    # Cases are a fixed six-condition grid. Common instance-seed draws are
    # shared across cases, training seeds and variants to preserve pairing.
    aggregates={v:[[sum(data[v][t][(ci,s)]['ttc'] for ci in range(6)) for s in instance_seeds]
                  for t in train_seeds] for v in data}
    draws=[]
    for mt,multiplicity_train in compositions(3,3):
        for it,multiplicity_instance in compositions(5,5):
            totals={v:sum(mt[i]*it[j]*aggregates[v][i][j] for i in range(3) for j in range(5)) for v in data}
            draws.append(((totals['fix']/totals['control']-1)*100,multiplicity_train*multiplicity_instance))
    draws.sort();weight=sum(w for _,w in draws);assert weight==84375
    def quantile(q):
        accumulated=0
        for value,multiplicity in draws:
            accumulated+=multiplicity
            if accumulated>=q*weight:return value
    interval=[quantile(.025),quantile(.975)]
    a=read(FLOW/'replication/control/breakdown/seed_83/progress.json')['best_validation_ttc']
    b=read(FLOW/'replication/fix/breakdown/seed_83/progress.json')['best_validation_ttc']
    result=dict(status='complete',scope='post-run descriptive robustness analysis; registered gate unchanged',
        generated_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        analysis_script_sha256=sha(Path(__file__)),paired_schedules=90,physical_confirmation_schedules=180,
        summary=summary,uncertainty=dict(method='exact empirical crossed bootstrap: resample 3 training seeds and 5 shared instance-seed clusters; keep all six cases fixed and both variants paired',
            confidence_level=.95,change_pct_interval=interval,resample_patterns=weight,unique_weighted_patterns=len(draws),
            includes_zero=interval[0]<=0<=interval[1],training_seed_count=3,instance_seed_cluster_count=5,
            limitation='exploratory interval with few independent clusters; 90 pairs are not treated as 90 independent training runs'),
        seed83_original_validation=dict(control_ttc=a,fix_ttc=b,change_pct=(b/a-1)*100),
        registered_directional_confirmation=read(FLOW/'optimization_gate.json')['improvement_confirmed'],
        recommendation='retain the local normalization choice as a candidate/ablation; independent evidence is insufficient for a stable performance claim',
        additional_training_episodes=0)
    (FLOW/'robustness_analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    marker='## 独立确认的稳健性复核'
    body=REPORT.read_text(encoding='utf8').split(marker)[0].rstrip()
    fresh=read(FLOW/'optimization_gate.json')['fresh_confirmation']
    lines=['','',marker,'',f'完成日期：{result["generated_at"]}。本节只分析已完成数据，不改变预先登记的筛选规则、检查点或原始结果。', '',
        f'180次新实例排程形成90个配对结果。相对仅并列处理，修正统计方案平均TTC从{summary["all"]["control_ttc"]:.2f}降至{summary["all"]["fix_ttc"]:.2f}，变化{summary["all"]["change_pct"]:+.2f}%；{summary["all"]["wins"]}对更好、{summary["all"]["losses"]}对更差。', '',
        '|训练seed|新实例TTC变化（相对仅并列处理）|','|---|---:|']
    for seed in train_seeds:lines.append(f'|{seed}|{fresh["seed_changes_pct"][str(seed)]:+.3f}%|')
    lines+=['',f'seed83在原验证集上，控制TTC={a:.2f}，修正TTC={b:.2f}，反而升高{result["seed83_original_validation"]["change_pct"]:.2f}%。原验证与新实例的绝对TTC不可直接比较，应分别在同一组实例上配对。', '',
        '|新实例工况|TTC变化|更好/更差|','|---|---:|---:|']
    for index in range(6):
        item=summary[f'case_{index}'];case=item['case']
        lines.append(f'|Jnew={case["jnew"]}, Ag={case["Ag"]}|{item["change_pct"]:+.2f}%|{item["wins"]}/{item["losses"]}|')
    lines+=['',f'按训练seed和共用实例seed进行交叉配对自助分析，保持6工况网格固定，穷举84375种有序重采样对应的1260种加权组合。TTC变化的探索性95%百分位区间为[{interval[0]:+.2f}%, {interval[1]:+.2f}%]，跨过零。只有3个训练seed和5个实例seed簇，区间用于描述不确定性，不宣称已建立显著或稳定优势。', '',
        '按预登记的均值方向、逐seed容许退化及seed83方向规则，自动确认标记为通过；它不等同于统计显著或已达到论文效果。新实例平均收益较小、工况方向混合，且seed83在原验证集退化，支持继续将该归一化人口选择保留为候选/消融。正式重训尚未启动。', '']
    REPORT.write_text(body+'\n'.join(lines),encoding='utf8')
    print(json.dumps(dict(mean_change_pct=summary['all']['change_pct'],interval=interval,
        wins=summary['all']['wins'],losses=summary['all']['losses'],seed83_validation_change_pct=result['seed83_original_validation']['change_pct']),ensure_ascii=False))


if __name__=='__main__':main()
