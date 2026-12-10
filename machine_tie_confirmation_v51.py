"""Independent new-instance validation of the frozen v50 inside-only policy."""
import argparse
import subprocess
import sys
import time
import machine_sampling_gate_v50 as prior

ROOT=prior.ROOT
STAGE=ROOT/'experiments/machine_tie_sampling_confirmation_20261122'
REPORT=ROOT.parent/'output/最高分并列受限采样新实例确认-v51-2026-11-22.md'
read,sha,atomic=prior.read,prior.sha,prior.atomic
SEEDS=prior.SEEDS
INSTANCES=(153101,153102,153103,153104,153105)
CASES=prior.CASES
ARMS=('mean','inside','full')

PROTOCOL='''# v51 最高分并列集合内受限采样：新实例独立确认

v50同批工况机制干预中，inside相对mean改善8.57%，full改善5.94%，outside单独退化3.68%；inside尚未通过新实例验证。本轮只确认已固定的inside策略，原mean、full和Lei为预先保留对照；不重新调采样幅度、不重新选择原模型、不重新打开失败的outside臂。

冻结原v25 pickup_prefix seed90/91/92第2000回合主模型和相同来源Lei末期模型。inside严格复用v50已冻结policy和Observer：计算原mean最高主评分集合T和PDR二级选择m，以sigma1抽一次z并按原Gaussian解码得到g，仅当g在T内才执行g，否则执行m；每步始终选择当前原mean最高主评分机器。mean与full同样复用该Observer。task/AGV原确定性策略、MS1/TS5/AS5、RMS/noise/critic/Adam/PopArt不变。Lei保持原层次动作、端到端低层和固定SCTA，不更改其本地实现定义。

五个未用实例153101..153105、六工况、三个既有训练来源。mean每来源30次，inside/full各三条固定动作流每来源90次，主方法630次；Lei每来源30次，共90次；新实例合计720次物理推理。先跑12条回归：每来源mean/inside/full各1条与Lei1条，均复现151101/case0的原TTC、reward、实例指纹和完整保存轨迹。回归全部通过才打开新实例；回归另计，总732条新推理。0新训练、0优化器步，不替换正式模型。

完全保持v49/v50动作流公式49000000+case_index*10000+100*instance+stream；mean使用stream0，inside/full使用1/2/3。新实例保证动作流种子与旧v49实例无重合，所有动作Generator与环境/全局RNG隔离。inside/full在相同前缀使用相同z，轨迹分歧后不声称仍为同一物理状态逐点配对。不挑最好动作流，不按结果补实例或变更种子。相同实例、工况的原物理输入指纹须在所有模型/臂和Lei间一致。

预注册主确认门槛：inside相对mean平均TTC至少降低3%，至少2/3训练来源改善、最差来源退化<=2%；三条流各自总体改善；至少4/5新实例改善、最差新实例退化<=2%。六工况全部报告，不据工况删行。full使用同一门槛作固定参考，主假设始终是inside，不在测试后选择winner。inside相对full另报告v50同样的工程非劣参考：整体退化<=1%、最差来源退化<=2%；这不是统计非劣性检验，不替代相对mean主门槛。

只读预检核对原Gaussian/sigma1/固定超参数、原mean/full与独立硬MinMax/PDR公式、inside不离开T、强制/故障/失效候选和无全局RNG副作用。新worker只复用原Observer，不另写或修改门控实现。12回归保存来源hash并与原轨迹逐记录精确比较；不计为测试得分。

每个新排程保存TTC、完整奖励、独立物理完工TTC、工作负载指纹、全状态前后签名和压缩逐决策记录。主方法记录全部角色输入/动作与机器mu/z/提案/T/执行，Lei记录原机器状态/动作。全局RNG每排程后恢复，所有网络/critic/noise/RMS/Adam/PopArt签名不变。独立进程复算全部主方法机器选择、每次z、源模型均值和Lei原动作，核对540个配对前缀：inside-vs-mean270对及inside-vs-full270对；前者首个执行分歧应为同分集合内改选，后者应为full跨严格排序而inside拒绝。

主要报告总体TTC、逐来源/实例/工况/动作流、配对胜负、全部门槛与同实例原Lei末期参考差距。90配对包含3个既有训练来源×6工况×5物理实例，不是90独立训练seed；三流是有限Monte Carlo估计。新实例验证不能证明所有训练初始化或长期重训有效，也不证明作者代码错误。原论文应用均值和并列细节未确认的边界保持，不改写v25 selected排名。通过也不自动发布/替换模型或新增2000回合训练。

全部代码、原模型、回归数据、实例和门槛在运行前冻结提交，最多两个隔离worker，逐排程原子保存和尝试记录；保留全部阴性。没有用新测试数据调整策略。
'''


def dest(method,arm,seed):return STAGE/'results'/method/arm/f'seed_{seed}'


def register():
    prior.verify();assert read(prior.STAGE/'completion_review.json')['status']=='verified_complete'
    assert read(prior.STAGE/'summary.json')['comparisons']['inside']['passes']
    assert not STAGE.exists()
    def ints(x):
        if isinstance(x,dict):return set().union(*(ints(v) for v in x.values())) if x else set()
        if isinstance(x,list):return set().union(*(ints(v) for v in x)) if x else set()
        return {x} if isinstance(x,int) and not isinstance(x,bool) else set()
    for path in (ROOT/'experiments').glob('*/plan.json'):assert not set(INSTANCES)&ints(read(path)),str(path)
    def seeds(instances):return {49000000+ci*10000+100*i+r for ci in range(6) for i in instances for r in [0,1,2,3]}
    assert not seeds(INSTANCES)&seeds(prior.INSTANCES)
    (STAGE/'source').mkdir(parents=True)
    names=['machine_tie_confirmation_v51.py','run_machine_tie_confirmation_v51.py','analyze_machine_tie_confirmation_v51.py','review_machine_tie_confirmation_v51.py']
    for n in names:(STAGE/'source'/n).write_bytes((ROOT/n).read_bytes())
    refs={str(prior.STAGE/n):sha(prior.STAGE/n) for n in ['completion_review.json','summary.json','plan.json','manifest.json']}
    for n in ['run_machine_sampling_gate_v50.py','run_formal_sampling_confirmation_v49.py','run_formal_marginal_v48.py']:
        refs[str(ROOT/n)]=sha(ROOT/n)
    models=read(prior.prior.STAGE/'plan.json')['models'];regressions={}
    for method in ['main','Lei']:
        for seed in SEEDS:
            path=ROOT/models[f'{method}/{seed}']['path']
            for f in path.iterdir():
                if f.is_file():refs[str(f)]=sha(f)
            for arm in (ARMS if method=='main' else ['native']):
                if method=='main' and arm in ['mean','full']:
                    source=prior.dest(arm,seed)/'regression.json';row=read(source)['row'];trace=prior.STAGE/row['trace'];nested=True
                elif method=='main':
                    source=prior.dest('inside',seed)/'c0_i151101_r1.json';row=read(source);trace=prior.STAGE/row['trace'];nested=False
                else:
                    source=prior.prior.dest('Lei','native',seed)/'c0_i151101_r0.json';row=read(source);trace=prior.prior.STAGE/row['trace'];nested=False
                assert sha(trace)==row['trace_sha256']
                refs[str(source)]=sha(source);refs[str(trace)]=sha(trace)
                regressions[f'{method}/{arm}/{seed}']=dict(path=str(source),nested=nested,trace=str(trace))
    p=dict(client_date='2026-11-22',protocol=PROTOCOL,seeds=list(SEEDS),instances=list(INSTANCES),cases=CASES,
        arms=list(ARMS),streams=[1,2,3],source_inputs=refs,models=models,regressions=regressions,
        source_sha256={n:sha(ROOT/n) for n in names},new_instance_schedules=720,regression_schedules=12,
        physical_schedules=732,new_training_episodes=0,optimizer_steps=0,max_workers=2,
        independent_new_instance_validation=True,formal_models_replaced=False)
    atomic(STAGE/'plan.json',p);atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    (STAGE/'research').mkdir()
    for n,t in {'protocol.md':PROTOCOL,'findings.md':'Pending independent five-instance confirmation of the frozen inside-only candidate.\n',
        'research-log.md':'Locked all732 schedules,five new physical instances,three streams,unchanged policy and confirmation gates before results.\n',
        'research-state.yaml':'phase: preregistered\nnew_training_episodes: 0\n'}.items():(STAGE/'research'/n).write_text(t,encoding='utf8')
    (ROOT.parent/'output/最高分并列受限采样确认方案-v51-2026-11-22.md').write_text(PROTOCOL,encoding='utf8')
    subprocess.run(['git','init','--quiet',str(STAGE)],check=True)
    subprocess.run(['git','-C',str(STAGE),'config','core.autocrlf','false'],check=True)
    subprocess.run(['git','-C',str(STAGE),'add','plan.json','plan_lock.json','source','research'],check=True)
    subprocess.run(['git','-C',str(STAGE),'commit','--quiet','-m','research(protocol): independent five-world confirmation of frozen mean-top sampling'],check=True)
    print('registered',sha(STAGE/'plan.json'),flush=True)


def verify():
    p=read(STAGE/'plan.json');assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    for n,d in p['source_sha256'].items():assert sha(ROOT/n)==sha(STAGE/'source'/n)==d,n
    for n,d in p['source_inputs'].items():assert sha(n)==d,n
    return p


def pool(jobs,phase):
    pending=list(jobs);active=[];logs=STAGE/'logs';logs.mkdir(exist_ok=True)
    try:
        while pending or active:
            while pending and len(active)<2:
                args,key,receipt=pending.pop(0)
                if receipt.exists():continue
                out=(logs/(key+'.out')).open('a',encoding='utf8');err=(logs/(key+'.err')).open('a',encoding='utf8')
                p=subprocess.Popen([sys.executable,'-X','utf8','run_machine_tie_confirmation_v51.py',*args],cwd=ROOT,stdout=out,stderr=err)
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


def jobs(command,receipt):
    return [([command,'--method',m,'--arm',a,'--seed',str(s)],f'{command}_{m}_{a}_{s}',dest(m,a,s)/receipt)
        for m in ['main','Lei'] for s in SEEDS for a in (ARMS if m=='main' else ['native'])]


def run():
    verify();subprocess.run([sys.executable,'-X','utf8','run_machine_tie_confirmation_v51.py','check'],cwd=ROOT,check=True)
    pool(jobs('regress','regression.json'),'twelve_native_and_candidate_regressions')
    atomic(STAGE/'regression_gate.json',dict(status='passed',schedules=12))
    pool(jobs('evaluate','complete.json'),'locked_new_instance_confirmation')
    subprocess.run([sys.executable,'-X','utf8','analyze_machine_tie_confirmation_v51.py'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'-X','utf8','review_machine_tie_confirmation_v51.py'],cwd=ROOT,check=True)
    verify();assert read(STAGE/'completion_review.json')['status']=='verified_complete'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['register','verify','run']);a=p.parse_args();globals()[a.command]()
