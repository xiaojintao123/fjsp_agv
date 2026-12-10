"""2x2 intervention on sampling changes within/outside original mean maxima."""
import argparse
import subprocess
import sys
import time
import formal_sampling_confirmation_v49 as prior

ROOT=prior.ROOT
STAGE=ROOT/'experiments/machine_sampling_gate_factorial_20261122'
REPORT=ROOT.parent/'output/机器并列与严格排序采样因果拆分-v50-2026-11-22.md'
read,sha,atomic=prior.read,prior.sha,prior.atomic
SEEDS=prior.SEEDS
INSTANCES=prior.INSTANCES
CASES=prior.CASES
ARMS=('mean','inside','outside','full')

PROTOCOL='''# v50 机器采样收益：原mean并列集合内/外的2×2干预

v49在新实例确认机器Gaussian采样改善5.94%，但仅45.04%的改选仍处在原mean最高分并列集合内。次数分类不能分解TTC。本轮冻结同三个正式模型，定义两个独立开关，在相同既有v49工况中真正执行四种策略，测量完整排程成本。

每次机器决策先按原mean计算主评分最高集合T（mask>0、精确float32最高分并列，原尺度6），原二级加权PDR选择记为m。按原固定sigma1抽一次三维z，原完整Gaussian选择为g。inside开关允许g落在T内时使用g；outside开关允许g落在T外时使用g；不允许时退回m。mean两个开关都关，inside仅开集合内，outside仅开集合外，full两个都开。集合外意味着原主评分严格低于最高分；包括原mean有并列但g跑到集合外的情况。inside始终保持原mean最高主评分，改变的只是部分同分选择；outside只允许跨越主评分严格排序的改选。所有臂每次调用均抽z，便于在共同前缀对齐，mean抽样不参与执行。

完全沿用v49的三来源90/91/92、三个实例151101..151103、六工况与三条动作流，并使用相同Generator种子公式49000000+case_index*10000+100*instance+stream。轨迹分歧后不声称仍在相同物理状态对齐噪声。task/AGV原确定性策略、sigma1、MS1、原硬MinMax、PDR二级规则、RMS/critic/noise/Adam/PopArt均不变，0训练、0优化器步。原论文应用直接用输出的定义保持说明；受限采样属于本地工程干预，不是已确认的作者纠错。

mean54条、full162条与Lei54条直接复用v49锁定结果及压缩轨迹，注册时逐文件hash锁定，共270条缓存结果；不重新选模型或实例。新增inside162条、outside162条，加六条控制回归，共330条新增物理推理。六回归为每来源原mean/full各1条（case0、151101、mean流0/full流1），须与对应缓存TTC/reward/fingerprint和全部机器输入/动作精确重现。全部六条通过才执行新策略。四主臂共有540条endpoint记录，加Lei54条参考，共594条endpoint逻辑结果，mean在三流比较中复用。

纯函数预检用独立MinMax/PDR公式、合成并列/唯一最高/失效与强制候选、固定历史保存状态，核对full等于原Gaussian、mean等于原控制、inside改选仍在T内、outside改选严格位于T外，开关全组合和Generator不消耗全局RNG。每条新增排程记录全部角色输入hash/动作及机器mu、z、g、T、实际执行和候选供独立重算。inside/outside每个配对的首次分歧前所有角色输入、动作与输出应一致，首次分歧仅可为同输入的机器选择。

主要结果是各臂完整TTC、相对mean与full的变化、每来源/每实例/每工况/每流、直接对照与交互。令Y00=mean,Y10=inside,Y01=outside,Y11=full，报告inside在outside关/开时效应Y10-Y00与Y11-Y01，outside在inside关/开时效应Y01-Y00与Y11-Y10，交互Y11-Y10-Y01+Y00。另报告对四策略族的对称Shapley分解：phi_inside=.5*((Y10-Y00)+(Y11-Y01))，phi_outside=.5*((Y01-Y00)+(Y11-Y10))；两者相加等于full-mean。不能把它当作原full轨迹每个动作的唯一因果贡献，也不能预测重新训练收益。

每个新策略的实用筛选门槛均为：相对mean平均TTC降低至少3%、至少2/3来源改善、最差来源退化<=2%、三流总体各自改善、至少2/3实例改善且最差实例退化<=2%。若inside通过，另报告相对full的非劣参考：总体退化<=1%、最差来源退化<=2%，该参考不能替代主门槛或宣称统计非劣性。全部阴性保留，不改采样幅度、阈值、实例或流。

这是同一批已暴露工况上的机制干预，非新的独立泛化确认。通过仅支持另行登记新实例验证；不自动更换正式模型、不新增训练。Lei继续用原第2000回合同实例缓存，保留本地实现说明，不改写v25 selected排名。最多两个隔离worker，逐排程原子保存和尝试记录；独立复核全部330次尝试、缓存来源、门控行为、源checkpoint、配对前缀、分解恒等式及所有门槛。
'''


def dest(arm,seed):return STAGE/'results'/arm/f'seed_{seed}'


def register():
    prior.verify();assert read(prior.STAGE/'completion_review.json')['status']=='verified_complete'
    assert not STAGE.exists();(STAGE/'source').mkdir(parents=True)
    names=['machine_sampling_gate_v50.py','run_machine_sampling_gate_v50.py','analyze_machine_sampling_gate_v50.py','review_machine_sampling_gate_v50.py']
    for n in names:(STAGE/'source'/n).write_bytes((ROOT/n).read_bytes())
    refs={str(prior.STAGE/n):sha(prior.STAGE/n) for n in ['completion_review.json','plan.json','manifest.json']}
    for n in ['run_formal_sampling_confirmation_v49.py','run_formal_marginal_v48.py']:refs[str(ROOT/n)]=sha(ROOT/n)
    cache=[]
    for method,arm,label in [('main','mean','mean'),('main','gaussian','full'),('Lei','native','Lei')]:
        for seed in SEEDS:
            for p in sorted(prior.dest(method,arm,seed).glob('c*_i*_r*.json')):
                row=read(p);trace=prior.STAGE/row['trace'];assert sha(trace)==row['trace_sha256']
                cache.append(dict(arm=label,path=str(p),sha256=sha(p),trace=str(trace),trace_sha256=sha(trace)))
    assert len(cache)==270
    atomic(STAGE/'cache_lock.json',dict(rows=cache,source_stage=str(prior.STAGE)))
    p=dict(client_date='2026-11-22',protocol=PROTOCOL,seeds=list(SEEDS),instances=list(INSTANCES),cases=CASES,
        source_inputs=refs,source_sha256={n:sha(ROOT/n) for n in names},cache_lock_sha256=sha(STAGE/'cache_lock.json'),
        new_physical_schedules=330,new_intervention_schedules=324,regression_schedules=6,cached_endpoints=270,
        endpoint_records=594,new_training_episodes=0,optimizer_steps=0,max_workers=2,independent_new_world_confirmation=False)
    atomic(STAGE/'plan.json',p);atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    (STAGE/'research').mkdir()
    for n,t in {'protocol.md':PROTOCOL,'findings.md':'Pending actual within/outside sampling interventions.\n',
        'research-log.md':'Locked four policies,330 new schedules,all270 cache references and all gate/decomposition definitions before outcomes.\n',
        'research-state.yaml':'phase: preregistered\nnew_training_episodes: 0\n'}.items():(STAGE/'research'/n).write_text(t,encoding='utf8')
    (ROOT.parent/'output/机器并列与严格排序因果拆分方案-v50-2026-11-22.md').write_text(PROTOCOL,encoding='utf8')
    subprocess.run(['git','init','--quiet',str(STAGE)],check=True)
    subprocess.run(['git','-C',str(STAGE),'config','core.autocrlf','false'],check=True)
    subprocess.run(['git','-C',str(STAGE),'add','plan.json','plan_lock.json','cache_lock.json','source','research'],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(protocol): gate Gaussian changes within and outside original mean maxima'],check=True)
    print('registered',sha(STAGE/'plan.json'),flush=True)


def verify():
    p=read(STAGE/'plan.json');assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    assert sha(STAGE/'cache_lock.json')==p['cache_lock_sha256']
    for n,d in p['source_sha256'].items():assert sha(ROOT/n)==sha(STAGE/'source'/n)==d,n
    for n,d in p['source_inputs'].items():assert sha(n)==d,n
    for r in read(STAGE/'cache_lock.json')['rows']:assert sha(r['path'])==r['sha256'],r['path']
    return p


def cache_rows():
    rows=[]
    for ref in read(STAGE/'cache_lock.json')['rows']:
        r=read(ref['path']);r['source_arm']=r['arm'];r['arm']=ref['arm'];r['cached']=True
        r['trace']=ref['trace'];r['source_path']=ref['path'];rows.append(r)
    return rows


def pool(jobs,phase):
    pending=list(jobs);active=[];logs=STAGE/'logs';logs.mkdir(exist_ok=True)
    try:
        while pending or active:
            while pending and len(active)<2:
                args,key,receipt=pending.pop(0)
                if receipt.exists():continue
                out=(logs/(key+'.out')).open('a',encoding='utf8');err=(logs/(key+'.err')).open('a',encoding='utf8')
                p=subprocess.Popen([sys.executable,'-X','utf8','run_machine_sampling_gate_v50.py',*args],cwd=ROOT,stdout=out,stderr=err)
                active.append((key,receipt,p,out,err))
            for x in list(active):
                key,receipt,p,out,err=x
                if p.poll() is not None:
                    out.close();err.close();active.remove(x)
                    assert p.returncode==0,(key,p.returncode)
                    assert receipt.exists(),str(receipt)
            atomic(STAGE/'queue.json',dict(status='running',phase=phase,remaining=len(pending),active=[dict(job=k,pid=p.pid) for k,_,p,_,_ in active]))
            if pending or active:time.sleep(3)
    except Exception:
        for _,_,p,_,_ in active:
            if p.poll() is None:p.terminate()
        for _,_,p,o,e in active:p.wait();o.close();e.close()
        raise


def run():
    verify();subprocess.run([sys.executable,'-X','utf8','run_machine_sampling_gate_v50.py','check'],cwd=ROOT,check=True)
    regs=[(['regress','--arm',a,'--seed',str(s)],f'regress_{a}_{s}',dest(a,s)/'regression.json') for s in SEEDS for a in ['mean','full']]
    pool(regs,'six_cached_endpoint_regressions')
    atomic(STAGE/'regression_gate.json',dict(status='passed',schedules=6))
    jobs=[(['evaluate','--arm',a,'--seed',str(s)],f'evaluate_{a}_{s}',dest(a,s)/'complete.json') for s in SEEDS for a in ['inside','outside']]
    pool(jobs,'within_outside_causal_interventions')
    subprocess.run([sys.executable,'-X','utf8','analyze_machine_sampling_gate_v50.py'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'-X','utf8','review_machine_sampling_gate_v50.py'],cwd=ROOT,check=True)
    verify();assert read(STAGE/'completion_review.json')['status']=='verified_complete'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['register','verify','run']);a=p.parse_args();globals()[a.command]()
