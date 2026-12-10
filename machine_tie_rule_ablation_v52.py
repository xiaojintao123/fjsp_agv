"""Prespecified tie-rule mechanisms on the already exposed v51 worlds."""
import argparse
from pathlib import Path
import subprocess
import sys
import time
import machine_tie_confirmation_v51 as prior

ROOT=prior.ROOT
STAGE=ROOT/'experiments/machine_tie_rule_ablation_20261123'
REPORT=ROOT.parent/'output/最高分并列二级规则消融-v52-2026-11-23.md'
read,sha,atomic=prior.read,prior.sha,prior.atomic
SEEDS,INSTANCES,CASES=prior.SEEDS,prior.INSTANCES,prior.CASES
ARMS=('zero_inside','uniform_top','adjust_top')
FILES=('machine_tie_rule_ablation_v52.py','run_machine_tie_rule_ablation_v52.py','analyze_machine_tie_rule_ablation_v52.py','review_machine_tie_rule_ablation_v52.py')

PROTOCOL='''# v52 最高分并列二级规则机制消融

v51冻结模型的受限Gaussian采样在五个新实例确认中相对mean降低TTC7.67%，但仍比原Lei末期参考高14.84%。90条mean轨迹的30247次并列均为MS=1与硬Min–Max的0+1/1+0边界，learned_pdr全部选调整项0。本轮进一步区分：简单均匀选择是否足够；Gaussian提案中心mu是否有用；是否可直接总选较高调整项。三个问题均预先保留，不在结果后选唯一winner。

这是使用已暴露v51实例153101..153105的机制消融，不是三个新策略的独立泛化确认。六工况、原来源90/91/92第2000回合模型、pickup_prefix本地EATP、MS1/TS5/AS5、task/AGV确定性动作、原硬Min–Max和float32精确同分条件不变。原模型/critic/Adam/PopArt/noise/RMS和全局RNG保持冻结。不更改任何v49/v50/v51代码或结果。

共同定义：用原actor均值mu计算原主评分最高有效集合T和原learned_pdr选择m。每个机器调用（含唯一候选）都用隔离Generator抽同一个三维z~N(0,I)，种子沿用49000000+case_index*10000+100*instance+stream。

zero_inside：以z（不是mu+z）按原解码器生成g；只有g属于原T时接受，否则执行m。仅移除提案的均值中心，定义T和回退m仍需要原学习模型，不能称为完全无学习策略。
uniform_top：按候选索引排列T，取u=0.5*erfc(-z[0]/sqrt(2))，选T中floor(u*|T|)项（数值端点夹到末项）。正态CDF给出均匀类别选择至浮点精度。始终返回原mu权重，仅替换二级同分规则；不要求此动作等于原learned_pdr选择。
adjust_top：在原T内先最大化机器调整特征，仍同分再最大化原mu的PDR加权分数，最后按原索引。返回原mu；不改变严格主评分排序。此臂为确定性，每个来源/工况/实例只运行一次，仍抽z以核对公共前缀，但不使用z选机。

zero_inside与uniform_top各3条固定流，每臂270次；adjust_top90次，共630条新物理推理。先用新Observer的mean/inside通路分别复现每个来源v51 case0/实例153101/流0或1的完整原轨迹、TTC、reward和指纹，6条回归全部通过后才运行新策略；总636次新推理。复用全部720条v51冻结结果（mean90、inside270、full270、Lei90），缓存只按hash读取，不计为新增推理。0训练、0优化器步、0正式模型替换，最多两个隔离worker。

预注册报告每个新策略相对mean、原inside、full与原Lei的总体/逐来源/五实例/六工况/动作流TTC及90个配对胜负。相对mean沿用工程改善门槛：总体降低至少3%，至少2/3来源改善、最差来源退化<=2%，至少4/5实例改善且最差实例<=2%；两个随机新臂的3流各自总体改善。adjust_top不适用三流门槛，不能把一条确定性排程称为三次独立运行。

三个新臂相对已确认inside分别使用同一工程非劣参考：总体退化<=1%、最差来源退化<=2%。这不是统计非劣检验。通过仅说明本次暴露工况的工程参考通过；未通过不能直接证明mu不可替代、随机化必需或全部差距由并列造成。完整报告所有正负结果，不按结果调采样幅度、门槛、实例、来源或动作流，不自动训练或替换模型。

预检独立公式核对主评分T/mean、三种选择、失效/故障mask、单候选、CDF数值端点、无全局RNG副作用；6条回归须逐记录精确一致。新Observer在所有角色记录输入hash、时间、动作、critic；机器另记录mu/z/T/提案/实际权重/CDF值。独立物理TTC、完工、工作负载指纹、前后全状态签名、RNG恢复逐排程核对。

隔离审计对全部630条新排程的每次机器z和解码/门控/二级规则逐项重算，每排程首中末核对源actor输出（共1890个状态），明确区分全量规则重算与抽样网络重算。核对1260个配对前缀：每条新轨迹对原mean及同流inside，adjust_top只对inside流1，首次执行分歧必须在相同原T内。分歧前所有角色输入/执行/critic一致，不将未执行权重或不同二级规则的调试字段误当物理分歧。轨迹分歧后不宣称继续处于同一物理状态。

90配对为3个既有训练来源×6工况×5共享物理实例，不是90次独立训练；3流为有限Monte Carlo。作者的并列实现和本地pickup_prefix含义仍未确认。本轮不改写正式selected排名，也不把一次机制消融写成论文优势复现。
'''

def dest(arm,seed):return STAGE/'results'/arm/f'seed_{seed}'

def trace_path(row):
    p=Path(row['trace']);return p if p.is_absolute() else STAGE/p

def cache_rows(check_traces=False):
    result=[]
    for ref in read(STAGE/'plan.json')['cached_rows']:
        p=Path(ref['path']);assert sha(p)==ref['sha256'],str(p)
        r=read(p);r['trace']=str(prior.STAGE/r['trace']);r['cached']=True
        if check_traces:assert sha(r['trace'])==r['trace_sha256']
        result.append(r)
    assert len(result)==720
    return result

def verify(caches=False):
    p=read(STAGE/'plan.json');assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    for n,d in p['source_sha256'].items():assert sha(ROOT/n)==sha(STAGE/'source'/n)==d,n
    for n,d in p['source_inputs'].items():assert sha(n)==d,n
    prior.verify();prior.prior.verify()
    if caches:cache_rows(True)
    return p

def archive(message):
    paths=[str(p.relative_to(STAGE)) for p in STAGE.rglob('*') if p.is_file() and '.git' not in p.relative_to(STAGE).parts and (p.suffix in ['.json','.jsonl','.py','.md','.yaml'] or p.name=='.gitignore')]
    for j in range(0,len(paths),60):subprocess.run(['git','-C',str(STAGE),'add','--',*paths[j:j+60]],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m',message],check=True)

def register():
    prior.verify();prior.prior.verify();assert read(prior.STAGE/'completion_review.json')['status']=='verified_complete'
    manifest=read(prior.STAGE/'manifest.json')
    for n,d in manifest['files'].items():assert sha(prior.STAGE/n)==d,n
    assert read(prior.STAGE/'summary.json')['comparisons']['inside']['passes']
    assert not STAGE.exists();(STAGE/'source').mkdir(parents=True)
    for n in FILES:(STAGE/'source'/n).write_bytes((ROOT/n).read_bytes())
    refs={str(prior.STAGE/n):sha(prior.STAGE/n) for n in ['plan.json','plan_lock.json','manifest.json','completion_review.json','summary.json','mean_tie_structure_census.json']}
    for n in ['run_machine_sampling_gate_v50.py','run_formal_sampling_confirmation_v49.py','run_formal_marginal_v48.py','run_machine_tie_confirmation_v51.py']:
        refs[str(ROOT/n)]=sha(ROOT/n)
    cached=[]
    for path in sorted((prior.STAGE/'results').glob('*/*/seed_*/c*_i*_r*.json')):
        r=read(path);assert sha(prior.STAGE/r['trace'])==r['trace_sha256']
        cached.append(dict(path=str(path),sha256=sha(path)))
    assert len(cached)==720
    regressions={}
    for seed in SEEDS:
        for arm,rep in [('mean',0),('inside',1)]:
            path=prior.dest('main',arm,seed)/f'c0_i153101_r{rep}.json'
            regressions[f'{arm}/{seed}']=dict(path=str(path),sha256=sha(path))
    p=dict(client_date='2026-11-23',protocol=PROTOCOL,seeds=list(SEEDS),instances=list(INSTANCES),cases=CASES,
        arms=list(ARMS),streams=[1,2,3],models=read(prior.STAGE/'plan.json')['models'],regressions=regressions,
        cached_rows=cached,source_inputs=refs,source_sha256={n:sha(ROOT/n) for n in FILES},
        new_policy_schedules=630,regression_schedules=6,physical_schedules=636,cached_schedules=720,
        new_training_episodes=0,optimizer_steps=0,max_workers=2,independent_new_instance_validation=False,formal_models_replaced=False)
    atomic(STAGE/'plan.json',p);atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    (STAGE/'research').mkdir()
    for n,t in {'protocol.md':PROTOCOL,'findings.md':'Pending prespecified exposed-world tie-rule mechanism ablation.\n',
        'research-log.md':'Locked three rule controls,630 new policy schedules and six exact regressions before opening new-arm results.\n',
        'research-state.yaml':'phase: preregistered\nnew_training_episodes: 0\n'}.items():(STAGE/'research'/n).write_text(t,encoding='utf8')
    (STAGE/'.gitignore').write_text('logs/\n**/traces/\n',encoding='utf8')
    (ROOT.parent/'output/最高分并列二级规则消融方案-v52-2026-11-23.md').write_text(PROTOCOL,encoding='utf8')
    subprocess.run(['git','init','--quiet',str(STAGE)],check=True)
    subprocess.run(['git','-C',str(STAGE),'config','core.autocrlf','false'],check=True)
    archive('research(protocol): exposed-world tie-rule mechanism controls')
    print('registered',sha(STAGE/'plan.json'),flush=True)

def pool(jobs,phase):
    pending=list(jobs);active=[];logs=STAGE/'logs';logs.mkdir(exist_ok=True)
    try:
        while pending or active:
            while pending and len(active)<2:
                args,key,receipt=pending.pop(0)
                if receipt.exists():continue
                out=(logs/(key+'.out')).open('a',encoding='utf8');err=(logs/(key+'.err')).open('a',encoding='utf8')
                p=subprocess.Popen([sys.executable,'-X','utf8','run_machine_tie_rule_ablation_v52.py',*args],cwd=ROOT,stdout=out,stderr=err)
                active.append((key,receipt,p,out,err))
            for x in list(active):
                key,receipt,p,out,err=x
                if p.poll() is not None:
                    out.close();err.close();active.remove(x)
                    assert p.returncode==0,(key,p.returncode);assert receipt.exists(),str(receipt)
            atomic(STAGE/'queue.json',dict(status='running',phase=phase,remaining=len(pending),active=[dict(job=k,pid=p.pid) for k,_,p,_,_ in active]))
            if pending or active:time.sleep(3)
    except Exception as exc:
        for _,_,p,_,_ in active:
            if p.poll() is None:p.terminate()
        for _,_,p,o,e in active:p.wait();o.close();e.close()
        atomic(STAGE/'queue.json',dict(status='failed',phase=phase,error=str(exc)));raise

def run():
    verify(True)
    subprocess.run([sys.executable,'-X','utf8','run_machine_tie_rule_ablation_v52.py','check'],cwd=ROOT,check=True)
    pool([(['regress','--arm',a,'--seed',str(s)],f'regress_{a}_{s}',dest(a,s)/'regression.json') for s in SEEDS for a in ['mean','inside']], 'six_exact_regressions')
    atomic(STAGE/'regression_gate.json',dict(status='passed',schedules=6))
    pool([(['evaluate','--arm',a,'--seed',str(s)],f'evaluate_{a}_{s}',dest(a,s)/'complete.json') for s in SEEDS for a in ARMS], 'locked_tie_rule_ablation')
    subprocess.run([sys.executable,'-X','utf8','analyze_machine_tie_rule_ablation_v52.py'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'-X','utf8','review_machine_tie_rule_ablation_v52.py'],cwd=ROOT,check=True)
    verify();assert read(STAGE/'completion_review.json')['status']=='verified_complete'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['register','verify','run']);a=p.parse_args();globals()[a.command]()
