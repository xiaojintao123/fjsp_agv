"""Frozen marginal-frequency controls on the exposed v51 worlds."""
import argparse
from pathlib import Path
import subprocess
import sys
import time
import machine_tie_rule_ablation_v52 as prior

ROOT=prior.ROOT
STAGE=ROOT/'experiments/machine_frequency_matching_20261123'
REPORT=ROOT.parent/'output/最高分并列改选频率匹配-v53-2026-11-23.md'
read,sha,atomic=prior.read,prior.sha,prior.atomic
SEEDS,INSTANCES,CASES=prior.SEEDS,prior.INSTANCES,prior.CASES
ARMS=('rate_global','rate_case')
FILES=('calibrate_machine_frequency_v53.py','machine_frequency_matching_v53.py','run_machine_frequency_matching_v53.py','analyze_machine_frequency_matching_v53.py','review_machine_frequency_matching_v53.py')
PROTOCOL='''# v53 原最高分并列内改选：频率匹配对照

v51原mu中心Gaussian受限采样相对mean改善7.67%，v52零中心/均匀/优先调整项分别退化11.47%/12.95%/62.56%。这些替代改变了改选频率，不能据此认定学习均值信息不可替代。本轮先控制可并列时实际改选的边际频率，比较状态自适应原inside与固定低概率规则。

只用冻结v51原inside的270条轨迹校准，不用TTC选概率。原轨迹机器调用360893次，原mean最高有效集合T至少两项90010次，执行索引不同于原mean选择m共12925次。精确全局目标rho=12925/90010=0.14359515609376736。18个来源×工况目标为各组changes/eligible，范围12.08%至16.64%。v52的约18%是原mean状态特定子集的解析近似，本轮不拿它充当原inside实际轨迹频率。完整来源行/轨迹hash、逐排程、逐来源/工况/几何计数在calibration.json中冻结；几何分层仅描述，不用于额外调参。

共同使用原actor均值mu定义原最高主评分集合T和原learned_pdr选择m。不改变严格主评分排序。每个机器调用（包括唯一候选）抽原三维z~N(0,I)，独立Generator种子沿用49000000+ci*10000+100*instance+stream。令u=Phi(z[0])、v=Phi(z[1])，两者独立至PRNG/浮点精度。若|T|>=2且u<rho，则用v在按索引排序的T去掉m之后均匀选一项，否则执行m。返回原mu，只覆盖二级同分选择。所有选择仍在原T中。

rate_global固定使用一个全局rho。rate_case固定使用当前加载来源seed与当前工况ci对应的rho；不读取实例未来轨迹、不读取未来并列次数或新TTC，不在线重估rho。所有18组预先存在，无缺失回退。来源/工况标签是实验预先给定的机制控制条件，不宣称现场策略一定能取得同样标签。两个控制仍用学习模型定义T/m，不能称为完全无学习策略。

主要问题是rate_case：控制来源×工况边际改选率后，原inside是否仍有优势。rate_global是预设的较粗控制，单独报告，不在事后挑唯一winner。两者各270条（3来源×6工况×5已暴露实例×3固定流），共540条新策略推理。先用新Observer的mean/inside通路复现v51每来源case0实例153101流0/1的完整轨迹、TTC、reward、指纹，共6条回归。全部通过后才打开新策略；总546条新物理推理。缓存v51的720条与v52的630条共1350条冻结结果，只核对hash不重跑。0训练、0优化器步、0正式模型替换；最多两个隔离worker。

匹配质量必须先于TTC解释。两个臂都检查实测改选率相对已分配目标：总体绝对误差<=1个百分点、最差来源<=2个百分点、最差来源×工况<=3个百分点。rate_global分配目标均为全局rho，不能声称按来源/工况精确匹配原inside。主要rate_case另要求相对原inside实测参考频率：总体<=1个百分点、最差来源<=2个百分点、最差来源×工况<=3个百分点。报告每组eligible、changes、目标、实测差和几何分层。任一适用质量门槛失败时，其匹配频率的TTC结论记为不充分，不按新结果重新校准rho或放宽门槛。这些是工程质量容差，不是统计显著性检验。

TTC预设工程非劣参考相对原inside：总体退化<=1%、最差来源<=2%。相对mean改善门槛保持总体至少降低3%、至少两个来源改善且最差来源<=2%、至少4/5实例改善且最差实例<=2%，三条流分别总体改善。频率质量通过后才解释这些TTC门槛；所有通过/失败均保留。若rate_case频率与工程非劣都通过，只支持本次暴露工况下粗分组固定概率足够；若匹配通过而TTC退化，只支持改选放在哪些状态上仍有作用，不证明mu不可被其他状态规则替代。分组频率相同仍未控制组内几何/时序位置及轨迹占用分布。

这不是新策略的独立新实例验证。世界仍为153101..153105、六工况、三个既有2000回合来源90/91/92；pickup_prefix本地EATP、原task/AGV确定性策略、MS1/TS5/AS5、硬Min–Max、原mask、RMS/noise/critic/Adam/PopArt不变。作者同分处理和本地EATP语义仍未确认，不更改正式selected排名。

预检核对独立原主评分/mean选择、CDF、rho=0/1、唯一/故障/失效候选与无全局RNG副作用。6条回归逐记录精确相同。逐新排程保存独立物理完工TTC、奖励、输入指纹、模型全状态签名、RNG恢复、全角色轨迹与mu/z/T/目标rho/u/v/实际动作。隔离审计逐机器调用重算全部540条新轨迹的z、原T、mean、固定概率与替代索引，每排程首中末核对源actor输出共1620个状态；检查1080组对原mean/同流inside的共享前缀，首次执行分歧必须在原T内。

校准与结果计数在独立复核中重聚合，频率质量、TTC门槛、全量解码重算和抽样actor输出核对明确分开。90个配对由三个既有训练来源×六工况×五共享物理实例组成，不是90个独立训练seed；三流为有限Monte Carlo。没有用新TTC选择概率、模型、实例、流或门槛。方案与全部代码/校准文件在新策略结果出现前提交。
'''

def dest(arm,seed):return STAGE/'results'/arm/f'seed_{seed}'
def trace_path(row):
    p=Path(row['trace']);return p if p.is_absolute() else STAGE/p
def probability(calibration,arm,seed,ci):
    return calibration['global_counts']['rate'] if arm=='rate_global' else calibration['source_case_counts'][f'{seed}/{ci}']['rate']
def cache_rows(traces=False):
    rr=[]
    for ref in read(STAGE/'plan.json')['cached_rows']:
        assert sha(ref['path'])==ref['sha256'];r=read(ref['path']);r['trace']=ref['trace'];r['cached']=True
        if traces:assert sha(ref['trace'])==r['trace_sha256']
        rr.append(r)
    assert len(rr)==1350;return rr
def verify(caches=False):
    p=read(STAGE/'plan.json');assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    assert sha(STAGE/'calibration.json')==p['calibration_sha256']
    for n,d in p['source_sha256'].items():assert sha(ROOT/n)==sha(STAGE/'source'/n)==d,n
    for n,d in p['source_inputs'].items():assert sha(n)==d,n
    prior.verify();prior.prior.verify();prior.prior.prior.verify()
    if caches:cache_rows(True)
    return p
def archive(message):
    paths=[str(p.relative_to(STAGE)) for p in STAGE.rglob('*') if p.is_file() and '.git' not in p.relative_to(STAGE).parts and (p.suffix in ['.json','.jsonl','.py','.md','.yaml'] or p.name=='.gitignore')]
    for j in range(0,len(paths),60):subprocess.run(['git','-C',str(STAGE),'add','--',*paths[j:j+60]],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m',message],check=True)
def register():
    import calibrate_machine_frequency_v53 as cal
    prior.verify(True);prior.prior.verify();assert read(prior.STAGE/'completion_review.json')['status']=='verified_complete'
    for stage in [prior.STAGE,prior.prior.STAGE]:
        for path,digest in read(stage/'manifest.json')['files'].items():assert sha(stage/path)==digest,path
    calibration=cal.build();assert not STAGE.exists();(STAGE/'source').mkdir(parents=True)
    atomic(STAGE/'calibration.json',calibration)
    for n in FILES:(STAGE/'source'/n).write_bytes((ROOT/n).read_bytes())
    cached=[]
    for stage,pattern in [(prior.prior.STAGE,'*/*/seed_*/c*_i*_r*.json'),(prior.STAGE,'*/seed_*/c*_i*_r*.json')]:
        for path in sorted((stage/'results').glob(pattern)):
            r=read(path);trace=stage/r['trace'];assert sha(trace)==r['trace_sha256'];cached.append(dict(path=str(path),sha256=sha(path),trace=str(trace)))
    assert len(cached)==1350
    refs={str(stage/n):sha(stage/n) for stage in [prior.STAGE,prior.prior.STAGE] for n in ['plan.json','plan_lock.json','manifest.json','completion_review.json','summary.json']}
    for n in ['run_machine_tie_rule_ablation_v52.py','review_machine_tie_rule_ablation_v52.py','run_machine_sampling_gate_v50.py','run_formal_sampling_confirmation_v49.py','run_formal_marginal_v48.py']:
        refs[str(ROOT/n)]=sha(ROOT/n)
    regressions={}
    for s in SEEDS:
        for a,rep in [('mean',0),('inside',1)]:
            path=prior.prior.dest('main',a,s)/f'c0_i153101_r{rep}.json';regressions[f'{a}/{s}']=dict(path=str(path),sha256=sha(path))
    p=dict(client_date='2026-11-23',protocol=PROTOCOL,seeds=list(SEEDS),instances=list(INSTANCES),cases=CASES,arms=list(ARMS),streams=[1,2,3],
        source_sha256={n:sha(ROOT/n) for n in FILES},source_inputs=refs,calibration_sha256=sha(STAGE/'calibration.json'),cached_rows=cached,regressions=regressions,
        new_policy_schedules=540,regression_schedules=6,physical_schedules=546,cached_schedules=1350,new_training_episodes=0,optimizer_steps=0,
        independent_new_instance_validation=False,formal_models_replaced=False,max_workers=2,primary_arm='rate_case')
    atomic(STAGE/'plan.json',p);atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    (STAGE/'research').mkdir()
    for n,t in {'protocol.md':PROTOCOL,'findings.md':'Pending global and source-case frequency controls on exposed worlds.\n','research-log.md':'Calibrated only reference actions;locked all546 new inferences and quality/TTC gates before results.\n','research-state.yaml':'phase: preregistered\nnew_training_episodes: 0\n'}.items():(STAGE/'research'/n).write_text(t,encoding='utf8')
    (STAGE/'.gitignore').write_text('logs/\n**/traces/\n',encoding='utf8')
    (ROOT.parent/'output/最高分并列频率匹配方案-v53-2026-11-23.md').write_text(PROTOCOL,encoding='utf8')
    subprocess.run(['git','init','--quiet',str(STAGE)],check=True);subprocess.run(['git','-C',str(STAGE),'config','core.autocrlf','false'],check=True)
    archive('research(protocol): frozen reference-rate matching controls')
    print('registered',sha(STAGE/'plan.json'),flush=True)
def pool(jobs,phase):
    pending=list(jobs);active=[];logs=STAGE/'logs';logs.mkdir(exist_ok=True)
    try:
        while pending or active:
            while pending and len(active)<2:
                args,key,receipt=pending.pop(0)
                if receipt.exists():continue
                out=(logs/(key+'.out')).open('a',encoding='utf8');err=(logs/(key+'.err')).open('a',encoding='utf8')
                proc=subprocess.Popen([sys.executable,'-X','utf8','run_machine_frequency_matching_v53.py',*args],cwd=ROOT,stdout=out,stderr=err)
                active.append((key,receipt,proc,out,err))
            for item in list(active):
                key,receipt,proc,out,err=item
                if proc.poll() is not None:
                    out.close();err.close();active.remove(item);assert proc.returncode==0,(key,proc.returncode);assert receipt.exists(),str(receipt)
            atomic(STAGE/'queue.json',dict(status='running',phase=phase,remaining=len(pending),active=[dict(job=k,pid=p.pid) for k,_,p,_,_ in active]))
            if pending or active:time.sleep(3)
    except Exception as exc:
        for _,_,proc,_,_ in active:
            if proc.poll() is None:proc.terminate()
        for _,_,proc,o,e in active:proc.wait();o.close();e.close()
        atomic(STAGE/'queue.json',dict(status='failed',phase=phase,error=str(exc)));raise
def run():
    verify(True);subprocess.run([sys.executable,'-X','utf8','run_machine_frequency_matching_v53.py','check'],cwd=ROOT,check=True)
    pool([(['regress','--arm',a,'--seed',str(s)],f'regress_{a}_{s}',dest(a,s)/'regression.json') for s in SEEDS for a in ['mean','inside']], 'six_exact_regressions')
    atomic(STAGE/'regression_gate.json',dict(status='passed',schedules=6))
    pool([(['evaluate','--arm',a,'--seed',str(s)],f'evaluate_{a}_{s}',dest(a,s)/'complete.json') for s in SEEDS for a in ARMS], 'locked_frequency_controls')
    subprocess.run([sys.executable,'-X','utf8','analyze_machine_frequency_matching_v53.py'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'-X','utf8','review_machine_frequency_matching_v53.py'],cwd=ROOT,check=True)
    verify();assert read(STAGE/'completion_review.json')['status']=='verified_complete'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['register','verify','run']);a=p.parse_args();globals()[a.command]()
