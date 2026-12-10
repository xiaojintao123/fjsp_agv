"""Exploratory read-only description; no TTC mediation claim or new rollout."""
import argparse
import gzip
import json
import subprocess
from collections import defaultdict

import formal_sampling_confirmation_v49 as c

STAGE=c.ROOT/'experiments/formal_sampling_tie_description_20261122'
REPORT=c.ROOT.parent/'output/机器采样与并列解码机制补充-v49-2026-11-22.md'


def register():
    c.verify();assert not STAGE.exists();STAGE.mkdir()
    source=c.ROOT/'describe_formal_sampling_ties_v49.py'
    (STAGE/source.name).write_bytes(source.read_bytes())
    plan=dict(purpose='exploratory description of whether machine sampling changes occur inside the exact top tie of original mean scores',
        registered_after_v48_positive_and_before_reading_v49_TTC_summary=True,
        parent_plan_sha256=c.sha(c.STAGE/'plan.json'),source_sha256=c.sha(source),
        all_main_arms=list(c.ARMS),all_parent_new_instance_traces=True,
        categories=['unchanged','changed_inside_mean_top_tie','changed_outside_mean_top_tie','changed_despite_unique_mean_top'],
        attributes='mean selected feature differences: SDPT column1 and fixed SCTM column3; descriptive only',
        limitations='each branch visits its own states; counts cannot apportion TTC benefit or prove a tie-rule intervention improves schedules',
        new_simulation_episodes=0,new_training_episodes=0,optimizer_steps=0)
    c.atomic(STAGE/'plan.json',plan);c.atomic(STAGE/'plan_lock.json',dict(sha256=c.sha(STAGE/'plan.json')))
    subprocess.run(['git','init','--quiet',str(STAGE)],check=True)
    subprocess.run(['git','-C',str(STAGE),'config','core.autocrlf','false'],check=True)
    subprocess.run(['git','-C',str(STAGE),'add','plan.json','plan_lock.json',source.name],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(protocol): exploratory read-only mean tie description'],check=True)
    print('registered exploratory description',flush=True)


def run():
    c.verify();assert c.read(c.STAGE/'completion_review.json')['status']=='verified_complete'
    p=c.read(STAGE/'plan.json');assert c.sha(STAGE/'plan.json')==c.read(STAGE/'plan_lock.json')['sha256']
    assert c.sha(__file__)==c.sha(STAGE/'describe_formal_sampling_ties_v49.py')==p['source_sha256']
    assert c.sha(c.STAGE/'plan.json')==p['parent_plan_sha256']
    import torch
    torch.set_num_threads(1)
    def empty():return dict(calls=0,mean_top_tied=0,changes=0,inside_mean_top_tie=0,outside_mean_top_tie=0,unique_mean_top_change=0,delta_SDPT_sum=0.,delta_SCTM_sum=0.)
    counters=defaultdict(empty);files=0
    for arm in c.ARMS:
        for seed in c.SEEDS:
            for path in sorted(c.dest('main',arm,seed).glob('c*_i*_r*.json')):
                row=c.read(path);trace=c.STAGE/row['trace'];assert c.sha(trace)==row['trace_sha256']
                with gzip.open(trace,'rt',encoding='utf8') as f:rr=json.load(f)
                groups=defaultdict(list)
                for r in rr:groups[len(r['mask'])].append(r)
                for group in groups.values():
                    f=torch.tensor([r['features'] for r in group]);m=torch.tensor([r['mask'] for r in group]);mu=torch.tensor([r['mu'] for r in group])
                    x=(f[:,:,:3]*mu[:,None,:]).sum(-1);norm=m!=0;valid=m>0
                    lo=x.masked_fill(~norm,torch.inf).min(1,keepdim=True).values;hi=x.masked_fill(~norm,-torch.inf).max(1,keepdim=True).values
                    y=(x-lo)/(hi-lo+1e-12);y=torch.where(hi-lo<1e-6,norm.sum(1,keepdim=True).clamp_min(1).float().reciprocal(),y)
                    score=((y+f[:,:,3])*torch.tensor([r['logit_scale'] for r in group])[:,None]).masked_fill(~valid,-1e9)
                    top=valid&(score==score.max(1,keepdim=True).values);tied=top.sum(1)>1
                    expected=x.masked_fill(~top,-torch.inf).argmax(1)
                    assert expected.tolist()==[r['mean_choice'] for r in group]
                    for j,r in enumerate(group):
                        changed=r['index']!=r['mean_choice'];inside=changed and bool(tied[j]) and bool(top[j,r['index']])
                        outside=changed and bool(tied[j]) and not bool(top[j,r['index']])
                        unique=changed and not bool(tied[j])
                        ds=float(f[j,r['index'],1]-f[j,r['mean_choice'],1]) if changed else 0.
                        dc=float(f[j,r['index'],3]-f[j,r['mean_choice'],3]) if changed else 0.
                        for key in [(arm,'all'),(arm,r['stratum']),(arm,f'seed{seed}')]:
                            v=counters[key];v['calls']+=1;v['mean_top_tied']+=int(tied[j]);v['changes']+=int(changed)
                            v['inside_mean_top_tie']+=int(inside);v['outside_mean_top_tie']+=int(outside);v['unique_mean_top_change']+=int(unique)
                            v['delta_SDPT_sum']+=ds;v['delta_SCTM_sum']+=dc
                files+=1
    rows=[]
    for (arm,group),v in counters.items():
        assert v['changes']==v['inside_mean_top_tie']+v['outside_mean_top_tie']+v['unique_mean_top_change']
        rows.append(dict(arm=arm,group=group,**v,inside_tie_share_of_changes=v['inside_mean_top_tie']/v['changes'] if v['changes'] else None,
            changed_SDPT_difference=v['delta_SDPT_sum']/v['changes'] if v['changes'] else None,
            changed_SCTM_difference=v['delta_SCTM_sum']/v['changes'] if v['changes'] else None))
    assert files==540
    result=dict(status='complete',trace_files=files,rows=rows,parent_completion_sha256=c.sha(c.STAGE/'completion_review.json'),
        new_simulation_episodes=0,new_training_episodes=0,optimizer_steps=0,TTC_causal_decomposition=False)
    c.atomic(STAGE/'summary.json',result)
    selected=[r for r in rows if r['group'] in ['all','2/2','3/3']]
    table='\n'.join(f"|{r['arm']}|{r['group']}|{r['calls']}|{r['changes']}|{r['inside_mean_top_tie']}|{r['outside_mean_top_tie']}|{r['unique_mean_top_change']}|" for r in selected)
    text=f'''# 机器采样与原均值并列结构：探索性只读补充

对v49全部540条主方法机器轨迹，只读重新计算原均值评分的精确最高分集合与PDR并列规则。未新增仿真或优化。各分支状态已经不同，下面的分类不能分摊TTC收益，也未验证随机并列策略的TTC。

|机器策略|候选结构|机器调用|相对mean改选|在mean最高分并列集合内改选|mean并列但改选到集合外|mean唯一最高分仍改选|
|---|---|---|---|---|---|---|
{table}

三类改选计数之和逐项等于全部改选数。首/中/末抽样之外，本补充在全部机器记录上重算原mean选择并与保存选择精确核对。SDPT/SCTM的已选属性差另保存在summary.json，正值表示该归一化属性更高；只是已访问状态中的属性描述。

当前固定MACHINE_TIE_POLICY=learned_pdr，用PDR二级排序确定同分机器。若大量采样改选仍在原mean最高分集合内，可优先隔离检验并列处理；若大量改选跨越严格最高分，则不能只归于并列处理。两者都需要新的单因素排程干预才能认定性能原因，本补充没有开展该干预。
'''
    REPORT.write_text(text,encoding='utf8');(STAGE/'final_report.md').write_text(text,encoding='utf8')
    subprocess.run(['git','-C',str(STAGE),'add','summary.json','final_report.md'],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(results): complete read-only machine tie classification'],check=True)
    print(json.dumps([r for r in rows if r['group']=='all'],ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['register','run']);a=parser.parse_args();globals()[a.command]()
