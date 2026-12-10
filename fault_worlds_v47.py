"""Future-fault conditional resampling, with all current inputs fixed."""
from pathlib import Path
import argparse
import shutil
import subprocess
import sys
import time
import scale_baseline_v46 as previous

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/baseline_fault_worlds_20261121'
REPORT=ROOT.parent/'output/条件基线未来故障与预测偏差拆分-v47-2026-11-21.md'
SEEDS=(410,411,412)
CASES=(2,5)
WORLDS,POLICIES=8,4
read,sha,atomic=previous.read,previous.sha,previous.atomic


def key(spec):return f"seed_{spec['seed']}_case_{spec['case_index']}"


def verify():
    p=read(STAGE/'plan.json');assert sha(STAGE/'plan.json')==read(STAGE/'plan_lock.json')['sha256']
    amendment={}
    if (STAGE/'technical_amendment.json').exists():
        assert sha(STAGE/'technical_amendment.json')==read(STAGE/'amendment_lock.json')['sha256']
        amendment=read(STAGE/'technical_amendment.json');assert amendment['original_plan_sha256']==sha(STAGE/'plan.json')
    for n,h in p['sources'].items():
        assert sha(STAGE/'source'/n)==h,n
        actual=amendment.get('sources',{}).get(n,h);assert sha(ROOT/n)==actual,n
        if actual!=h:assert sha(STAGE/'amended_source'/n)==actual,n
    for n,h in p['protected'].items():assert sha(n)==h,n
    return p


def world_seed(spec,w):return 470000000+spec['seed']*100000+spec['case_index']*1000+w
def policy_seed(spec,w,r):return 47000000+spec['seed']*100000+spec['case_index']*1000+w*10+r


def register():
    assert not STAGE.exists();previous.verify()
    protected=dict(read(previous.STAGE/'plan.json')['protected'])
    for n in ('scale_fit_v46.py','baseline_worker_v45.py','stage_credit_worker_v43.py','env/shop_env.py','env/machine.py','agent/state_action.py'):
        protected[str(ROOT/n)]=sha(ROOT/n)
    for n in ('head_selection_lock.json','completion_manifest.json','summary.json'):
        protected[str(previous.STAGE/n)]=sha(previous.STAGE/n)
    selections=read(previous.STAGE/'head_selection_lock.json')
    for s in selections.values():protected[s['selected_path']]=s['selected_sha256']
    jobs=[]
    for seed in SEEDS:
        for ci in CASES:
            root=previous.OLD_STAGE/'roots'/f'seed_{seed}_case_{ci}';spec=read(root/'descriptor.json')
            for n in ('snapshot.pkl','descriptor.json','scores.npz','anchor.json','ending_rng.pkl','ending_norm.pkl'):
                protected[str(root/n)]=sha(root/n)
            spec.update(source_root=str(root));jobs.append(spec)
    sources=['fault_worlds_v47.py','fault_world_worker_v47.py','analyze_fault_worlds_v47.py','live_fault_worlds_v47.py']
    p=dict(version=47,client_date='2026-11-21',question='how much of fixed-world baseline discrepancy is explained by future fault randomness',
        jobs=jobs,seeds=list(SEEDS),case_indices=list(CASES),roots=6,worlds=8,policies_per_world=4,
        total_continuations=sum(len(j['machine_ids']) for j in jobs)*8*4,original_bridge_replays=6,
        root_scope='v45 case2=150new/light and case5=200new/heavy for all3 source policies; includes both requested focus roots plus412 controls; only2 old physical instances,not six-case performance evidence',
        conditional_kernel='for every currently healthy machine redraw residual next failure by native _schedule_next_failure(machine,now); preserve all ongoing repairs and observed past; seed an independent native environment RNG for all subsequent failure/repair draws',
        justification='native exponential healthy lifetimes have memoryless residual law; preserve MTBF/MTTR andAg. Existing repairs,future job arrivals,processing data,and other latent factors remain fixed',
        observability_gate='all current task/machine/conditionalAGV states,candidate features/masks,critic input/value,machine probabilities unchanged for every world; original cache replay verified before outcomes',
        random_scope_gate='breakdown on;rework and variable transport off; future jobs already pre-generated; only native post-root environment RNG consumers are breakdown/repair',
        history='no past event times,statuses,queues,locations,processing progress or current repair completions changed; raw old logs retain originally sampled latent schedule targets as historical records, new residual schedules stored separately',
        worlds_seeds='470000000+source*100000+case*1000+world',policy_seeds='47000000+source*100000+case*1000+world*10+replicate',
        pairing='independent policy streams across worlds,paired across machine alternatives within each world/replicate; same world exogenous fault events on common horizon',
        predictors='all18 locked v46 selected auxiliary heads, no refits; primary full_replay/per_source for all6 roots; other5 heads per root supplementary',
        primary='ordinary conditional-GAE mean averaged over8 fault worlds and4 future-policy streams; approximate t(df7) world-cluster intervals, Bonferroni6; material discrepancy>=.1 historical standardized units and interval excludes primary prediction',
        decomposition='offset gap = prediction-minus-world-average + world-average-minus-original-fixed-world estimate; sample between-world variance minus within-world policy variance/4,report unclipped and nonnegative versions',
        caveat='partial conditional kernel only; current repair times and future job arrivals remain fixed; auxiliary pooled inputs may alias full state. Remaining discrepancy is not proven learnable error or a model code bug',
        variance='native full machine score trace variance over actions/worlds/policy; current inputs fixed and scalar predictions action independent; compare learned offsets,world-marginal oracle andworld-specific oracle; crossfit worlds4/4 and policies2/2',
        admission='diagnostic only,no training gate or automatic PPO/auxiliary training; do not add future timers as model inputs',
        stopping='all6 roots,all8 worlds,all4 policy streams/all feasible machines; no outcome-based extra worlds,head changes,training orLei changes',
        PPO_optimizer_steps=0,auxiliary_optimizer_steps=0,formal_models_replaced=False,
        sources={n:sha(ROOT/n) for n in sources},protected=protected)
    STAGE.mkdir()
    for name in ('source','roots','logs','progress','results','research'):(STAGE/name).mkdir()
    for n in sources:shutil.copy2(ROOT/n,STAGE/'source'/n)
    atomic(STAGE/'plan.json',p);atomic(STAGE/'plan_lock.json',dict(sha256=sha(STAGE/'plan.json')))
    text='''# v47 未来故障与基线偏差拆分

固定旧v45六个根（各source的150轻故障、200重故障），保留当前状态、工件流、已有维修。只对当前健康机器的未发生故障残余时间按本地原生指数分布重抽，并使用新的原生环境RNG续出未来故障/维修。指数分布无记忆性支持这一局部条件抽样；不更改MTBF、MTTR或Ag。

必须先通过动态观测不变门槛：任务/机器/条件AGV状态、候选特征/掩码、critic值和选机概率均一致；现有维修、过去事件时间和工作量不变。重新采样后的当前公共特征与原缓存一致，6条原RNG轨迹精确重放。返工、模糊运输关闭，后续环境随机数只用于故障/维修。

每根8个独立未来故障世界，每世界4条独立策略流，机器间配对。固定全量预算，不按结果追加。原v46辅助头只读选模版本，不拟合任何新头；主模型0更新。用8个世界均值的clusterSE及近似t区间检查原预测是否仍有超过0.1单位的差距；主比较6根作Bonferroni校正。报告未来故障分量、策略MC误差、世界平均偏移和原世界偏移。

这是局部诊断：已有维修时长、未到达工件流及其他隐变量保持固定，输入池化也可能丢失已知信息。世界平均值不是完整E[GAE|仅观测输入]的真值；剩余差距不能直接命名为可学偏差。不会把未来日历塞进网络，也不会据此启动训练或声称TTC/Lei优势。
'''
    (STAGE/'research/protocol.md').write_text(text,encoding='utf8')
    (STAGE/'research/research-state.yaml').write_text('phase: preregistered\nPPO_training_started: false\n',encoding='utf8')
    (STAGE/'research/research-log.md').write_text('# Log\n\nRegistered partial conditional future-fault diagnostic; no models trained.\n',encoding='utf8')
    (ROOT.parent/'output/未来故障条件重采样方案-v47-2026-11-21.md').write_text(text,encoding='utf8')
    subprocess.run(['git','init','-q',str(STAGE)],check=True);subprocess.run(['git','-C',str(STAGE),'add','source','plan.json','plan_lock.json','research'],check=True)
    subprocess.run(['git','-C',str(STAGE),'-c','user.name=Codex','-c','user.email=codex@local','commit','-qm','research(protocol): distinguish future fault worlds from baseline bias'],check=True)
    print(p['total_continuations'],sha(STAGE/'plan.json'),flush=True)


def parallel(command,phase):
    pending=list(SEEDS);active=[]
    try:
        while pending or active:
            while pending and len(active)<2:
                seed=pending.pop(0);o=(STAGE/'logs'/f'{command}_{seed}.out').open('a',encoding='utf8');e=(STAGE/'logs'/f'{command}_{seed}.err').open('a',encoding='utf8')
                child=subprocess.Popen([sys.executable,'-X','utf8','fault_world_worker_v47.py',command,'--seed',str(seed)],cwd=ROOT,stdout=o,stderr=e)
                active.append((seed,child,o,e))
            for entry in list(active):
                seed,child,o,e=entry
                if child.poll() is not None:
                    active.remove(entry);o.close();e.close();assert child.returncode==0,(command,seed,child.returncode)
            atomic(STAGE/'queue.json',dict(status='running',phase=phase,active=[dict(seed=s,pid=p.pid) for s,p,_,_ in active],
                completed=len(list((STAGE/'results').glob('*/*/m*_r*.json.gz'))),total=read(STAGE/'plan.json')['total_continuations'],PPO_optimizer_steps=0,auxiliary_optimizer_steps=0))
            if pending or active:time.sleep(2)
    finally:
        for _,p,o,e in active:
            if p.poll() is None:p.terminate()
            p.wait();o.close();e.close()


def run():
    plan=verify()
    try:
        parallel('prepare','observable_invariance_and_bridges')
        receipts=[read(STAGE/'progress'/f'prepare_{s}.json') for s in SEEDS]
        assert all(r['status']=='passed' for r in receipts)
        atomic(STAGE/'preflight_gate.json',dict(status='passed',receipts=receipts,worlds=48,original_bridge_replays=6))
        parallel('run','future_fault_worlds')
        subprocess.run([sys.executable,'-X','utf8','analyze_fault_worlds_v47.py'],cwd=ROOT,check=True)
        verify();atomic(STAGE/'queue.json',dict(status='complete',phase='verified_complete',completed=plan['total_continuations'],total=plan['total_continuations'],PPO_optimizer_steps=0,auxiliary_optimizer_steps=0,report=str(REPORT)))
    except BaseException as exc:atomic(STAGE/'queue.json',dict(status='failed',error=repr(exc),PPO_optimizer_steps=0,auxiliary_optimizer_steps=0));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['register','run']);a=p.parse_args()
    register() if a.command=='register' else run()
