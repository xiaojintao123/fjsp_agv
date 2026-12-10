"""Wait for all v14 results, then run one diagnostic worker at a time."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace as NS
import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import main_followup_common_v15 as c
import run_fault_full_budget_v14 as previous

FILES=['main_followup_common_v15.py','diagnose_main_mechanism_v15.py','report_main_mechanism_v15.py','run_main_followup_v15.py']


def setup():
    previous.verify();c.STAGE.mkdir(parents=True,exist_ok=True)
    if (c.STAGE/'plan.json').exists():c.verify();return
    assert not (c.STAGE/'diagnosis').exists()
    deps={}
    def lock(path):deps[path.relative_to(c.ROOT).as_posix()]=c.sha(path)
    old=c.ROOT/'experiments/v8_followup_20261102'
    for rel,value in c.read(old/'comparison_manifest.json')['files'].items():
        path=c.ROOT/rel;assert c.sha(path)==value;lock(path)
    v8=c.ROOT/'experiments/paper_state_fix_20261030'
    for rel,value in c.read(v8/'source_v8_hashes.json').items():
        path=v8/'source_v8'/rel;assert c.sha(path)==value;lock(path)
    for path in (c.PREVIOUS/'plan.json',c.PREVIOUS/'implementation_hashes.json',c.PREVIOUS/'evaluation_lock.json'):lock(path)
    models={}
    for seed in (84,85,86):
        for arm in ('A','B'):
            ref=c.read(c.PREVIOUS/'evaluation_lock.json')['models'][f'{arm}/{seed}/selected']
            models[f'{arm}/{seed}']=ref
            folder=Path(ref['model_path']);assert c.sha(folder/'checkpoint_manifest.json')==ref['manifest_sha256']
            lock(folder/'checkpoint_manifest.json')
            for name,value in c.read(folder/'checkpoint_manifest.json')['files'].items():
                assert c.sha(folder/name)==value;lock(folder/name)
    lei=old/'comparison/Lei/breakdown/seed_50/best'
    for path in lei.iterdir():
        if path.is_file():lock(path)
    hashes={name:c.sha(c.ROOT/name) for name in FILES}
    source=c.STAGE/'source';source.mkdir()
    for name in FILES:shutil.copy2(c.ROOT/name,source/name)
    plan=dict(registered_at=time.time(),predecessor_plan_sha256=c.sha(c.PREVIOUS/'plan.json'),
        start_gate='v14 pipeline AND results complete, all 6 training histories valid; no early diagnosis',
        cases=c.read(c.PREVIOUS/'plan.json')['cases'],diagnostic_seeds=list(range(72000,72005)),
        main_models=models,lei_model=dict(path=str(lei),training_seed=50,local_definition=True),
        main_conditions=['A/B each training seed84/85/86, selected checkpoint, MS1','same checkpoint, MS0'],
        diagnostic_schedules=390,preflight_schedules=8,additional_training_episodes=0,
        single_heavy_worker=True,instance_pool='new diagnosis instances, not model-selection or final-test instances',
        checkpoint_selection_changed=False,MS0_role='intervention only; retain public MS1 in paper method',
        probes='every50th actual machine decision; 64 independent local-RNG unit-Gaussian draws; no policy mutation',
        accounting='exclusive job-time partitions and separate concurrent resource minutes; overdue-state integral not causal attribution',
        lei_limitation='one locally defined seed50 model; not a matched multi-training-seed formal comparison',
        third_step_gate='review diagnosed semantic conflicts and determine affected runs before freezing/retraining; never auto-promote a higher score',
        original_reserved_final_test_used=False,locked_dependencies=deps,implementation_sha256=hashes)
    c.atomic(c.STAGE/'implementation_hashes.json',hashes)
    c.atomic(c.STAGE/'plan.json',plan);c.atomic(c.STAGE/'plan_lock.json',dict(sha256=c.sha(c.STAGE/'plan.json')))
    c.verify()


def unit():
    # Analytic physical accounting fixture: process1, queue1, transport1; tardy cost2.
    job=NS(job_id=0,arrival_time=0.,due_date=2.,weight=2.,completed=False,current_op_idx=0,
        deliveries_completed=1,location='machine_0',operations=[dict(processing_time=1.)])
    job.current_operation=lambda:dict(machine_type=0)
    machine=NS(machine_id=0,machine_type=0,current_job=job,input_buffer=[],queue_operations={},broken_until=0.)
    machine.is_broken=lambda t:False
    agv=NS(current_task=None,phase=None)
    env=NS(machines=[machine],agvs=[agv],jobs=[job]);ledger=c.Ledger()
    ledger.integrate(env,0.,1.)
    machine.current_job=None;machine.input_buffer=[job];ledger.integrate(env,1.,2.)
    machine.input_buffer=[];agv.current_task=dict(job=job);agv.phase='delivery';ledger.integrate(env,2.,3.)
    assert dict(ledger.job_time[0])==dict(processing=1.,machine_queue=1.,loaded_transport=1.)
    assert sum(ledger.job_late[0].values())==2.
    job.completed=True;job.completion_time=3.;job.location='finished'
    env.done=True;env.current_time=3.;env.cum_machine_idle_time=2.;env.v15_ledger=ledger
    env.v15_initial=c.static_jobs([job])
    checks=c.AccountingMixin.accounting(env,2.)
    assert all(checks[k] for k in ('job_partition_verified','ttc_partition_verified','resource_partition_verified'))
    assert c.fingerprint(env.v15_initial)==c.fingerprint(c.static_jobs([job]))
    c.atomic(c.STAGE/'unit_validation.json',dict(status='passed',analytic_time_and_cost_fixture=True,
        resource_minutes_separate=True,plan_sha256=c.sha(c.STAGE/'plan.json')))


CACHE={};CACHE_LOCK=threading.Lock()
def cached(p):
    try:
        st=p.stat();key=(st.st_mtime_ns,st.st_size)
        with CACHE_LOCK:
            if p not in CACHE or CACHE[p][0]!=key:CACHE[p]=(key,c.read(p))
            return CACHE[p][1]
    except (OSError,ValueError):return {}


def projection():
    jobs=[]
    for seed in (84,85,86):
        for arm in ('A','B'):
            for ms in (1,0):
                label=f'{arm}_{seed}_MS{ms}';jobs.append(dict(label=label,**cached(c.STAGE/'diagnosis'/label/'progress.json')))
    jobs.append(dict(label='Lei_seed50',**cached(c.STAGE/'diagnosis/Lei_seed50/progress.json')))
    evaluations=[]
    for seed in (84,85,86):
        for arm in ('A','B'):
            for label in ('selected','final'):
                p=cached(c.PREVIOUS/'evaluation'/label/arm/f'seed_{seed}/progress.json')
                evaluations.append(dict(label=f'{arm}{seed}/{label}',**p))
    return dict(state=cached(c.STAGE/'progress.json'),previous=cached(c.PREVIOUS/'pipeline_status.json'),
        diagnosis=jobs,evaluation=evaluations,time=time.time())


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>主实验后续队列</title><style>body{margin:0;background:#f4f6fa;color:#25324a;font:15px system-ui,"Microsoft Yahei"}main{max-width:1100px;margin:auto;padding:28px}section{background:white;border:1px solid #dfe5ef;border-radius:12px;padding:20px;margin:18px 0}h1{font-size:25px}h2{font-size:18px}p{line-height:1.7;color:#607089}table{width:100%;border-collapse:collapse}td,th{padding:10px;border-bottom:1px solid #edf0f5;text-align:left}progress{width:100%;height:22px;accent-color:#346ee0}.bad{color:#b52f37}a{color:#346ee0}.muted{font-size:13px}</style><main><h1>主实验后续队列</h1><p>① 六模型独立评估 → ② 机器决策 / MS / Lei诊断 → ③ 审查确认冲突后冻结与重训。每次仅一个计算进程。</p><section><h2 id="stage">读取状态</h2><p id="current"></p><p id="error" class="bad"></p><a href="http://127.0.0.1:2506/" target="_blank">查看六模型训练曲线</a></section><section><h2>第一步：新实例评估</h2><p id="evalCount"></p><progress id="ev" max="1440"></progress><p class="muted">计入selected和final两个报告口径；同一检查点的确定性结果可复用，不视为新的独立样本。</p><table><tbody id="evalRows"></tbody></table></section><section><h2>第二步：390个诊断排程（预检8次另计）</h2><progress id="diag" max="390"></progress><table><tbody id="diagRows"></tbody></table><p class="muted">MS=0为冻结模型干预，保留论文MS=1作为主方法。Lei只有一个历史训练seed，不能当作匹配多训练seed的正式优越性比较。诊断不会自动追加训练。</p></section><p id="updated" class="muted"></p></main><script>async function update(){try{let d=await(await fetch('/data',{cache:'no-store'})).json(),s=d.state;document.getElementById('stage').textContent=s.status==='waiting_first_stage'?'等待六模型评估全部完成':s.status==='diagnosis_complete_review_required'?'诊断完成，待审查修复依据':s.stage||s.status||'准备';document.getElementById('current').textContent='当前：'+(s.job||d.previous.job||'准备')+' · '+(s.status||'')+' · 首阶段：'+(d.previous.status||'');document.getElementById('error').textContent=s.error||'';let ev=d.evaluation.reduce((n,r)=>n+(r.completed||0),0);document.getElementById('evalCount').textContent=ev+' / 1440 个报告口径排程';document.getElementById('ev').value=ev;document.getElementById('evalRows').innerHTML=d.evaluation.map(r=>`<tr><td>${r.label}</td><td>${r.completed||0} / 120</td><td>${r.status||'待运行'}${r.reused?'（复用）':''}</td></tr>`).join('');document.getElementById('diag').value=d.diagnosis.reduce((n,r)=>n+(r.completed||0),0);document.getElementById('diagRows').innerHTML=d.diagnosis.map(r=>`<tr><td>${r.label}</td><td>${r.completed||0} / 30</td><td>${r.status||'待运行'}</td></tr>`).join('');document.getElementById('updated').textContent='页面更新：'+new Date(d.time*1000).toLocaleString()}catch(e){document.getElementById('error').textContent=e.message}}update();setInterval(update,5000)</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        if self.path.split('?')[0]=='/data':payload=json.dumps(projection(),ensure_ascii=False).encode();kind='application/json'
        elif self.path.split('?')[0]=='/':payload=HTML.encode();kind='text/html'
        else:self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',kind+'; charset=utf-8');self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)


def run():
    setup();owner=c.STAGE/'owner.json'
    if owner.exists():assert not previous.pid_active(c.read(owner)['pid']),'Followup controller already active'
    old=cached(c.STAGE/'progress.json')
    assert not old.get('child_pid') or not previous.pid_active(old['child_pid']),'Previous diagnostic worker still active'
    c.atomic(owner,dict(pid=os.getpid(),started=time.time()))
    state=dict(status='waiting_first_stage',stage='waiting_first_stage',controller_pid=os.getpid(),
        child_pid=None,training_episodes_added=0,started=time.time(),updated=time.time())
    wake=None
    def publish(**kw):state.update(kw,updated=time.time());c.atomic(c.STAGE/'progress.json',state)
    def job(name,args,receipt,good):
        c.verify()
        if receipt.exists() and good(c.read(receipt)):publish(job=name,job_status='reused');return
        stamp=time.time_ns();logs=c.STAGE/'logs';logs.mkdir(exist_ok=True)
        out=logs/f'{name}_{stamp}.out.log';err=logs/f'{name}_{stamp}.err.log'
        env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONUTF8='1')
        with out.open('wb') as stdout,err.open('wb') as stderr:
            p=subprocess.Popen([sys.executable,'-u',*args],cwd=c.ROOT,env=env,stdout=stdout,stderr=stderr,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            publish(job=name,job_status='running',child_pid=p.pid,stdout=str(out),stderr=str(err))
            while p.poll() is None:publish();time.sleep(3)
        publish(child_pid=None,job_exit_code=p.returncode)
        assert p.returncode==0,f'{name} failed; see {err}'
        assert receipt.exists() and good(c.read(receipt)),f'{name} receipt missing or invalid'
        c.verify();publish(job_status='complete')
    try:
        unit();publish()
        while True:
            first=c.read(c.PREVIOUS/'pipeline_status.json')
            if first['status']=='complete':
                assert c.read(c.PREVIOUS/'results.json')['status']=='complete';previous.audit_training();break
            if first['status']=='failed':raise RuntimeError('v14 failed; resume/repair first stage before diagnosis')
            if time.time()-first['updated']>60 and not previous.pid_active(first['controller_pid']):
                raise RuntimeError('v14 controller absent with stale state; refusing to bypass unfinished evaluation')
            publish(job=first.get('job'),predecessor_status=first['status']);time.sleep(20)
        if os.name=='nt':
            wake=ctypes.WinDLL('kernel32',use_last_error=True).SetThreadExecutionState
            wake.argtypes=[ctypes.c_uint32];wake.restype=ctypes.c_uint32
            active=bool(wake(0x80000001));c.atomic(c.STAGE/'power_guard.json',dict(active=active,pid=os.getpid()))
        publish(status='running',stage='preflight',job=None)
        job('preflight_main',['diagnose_main_mechanism_v15.py','preflight-main'],c.STAGE/'preflight_main.json',lambda r:r['status']=='passed')
        job('preflight_lei',['diagnose_main_mechanism_v15.py','preflight-lei'],c.STAGE/'preflight_lei.json',lambda r:r['status']=='passed')
        publish(stage='diagnosis')
        for seed in (84,85,86):
            for arm in ('A','B'):
                for ms in (1,0):
                    label=f'{arm}_{seed}_MS{ms}'
                    job(label,['diagnose_main_mechanism_v15.py','evaluate','--arm',arm,'--seed',str(seed),'--ms',str(ms)],
                        c.STAGE/'diagnosis'/label/'results.json',lambda r:r.get('status')=='complete' and len(r['rows'])==30)
        job('Lei_seed50',['diagnose_main_mechanism_v15.py','evaluate','--lei'],c.STAGE/'diagnosis/Lei_seed50/results.json',
            lambda r:r.get('status')=='complete' and len(r['rows'])==30)
        publish(stage='report')
        job('report',['report_main_mechanism_v15.py'],c.STAGE/'results.json',lambda r:r['status']=='complete')
        publish(status='diagnosis_complete_review_required',stage='review_repair_evidence',child_pid=None,
            completed_diagnostic_schedules=390,automatic_formal_retraining_started=False,finished=time.time())
    except BaseException as error:
        publish(status='failed',error=str(error),finished=time.time());raise
    finally:
        if wake:wake(0x80000000);c.atomic(c.STAGE/'power_guard.json',dict(active=False,released=True,pid=os.getpid()))
        c.atomic(owner,dict(pid=os.getpid(),finished=time.time(),status=state['status']))


def serve():
    # Separate lifetime: a failed queue can be resumed while its status view stays up.
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    c.atomic(c.STAGE/'live_server.json',dict(pid=os.getpid(),port=server.server_port,url=f'http://127.0.0.1:{server.server_port}/'))
    server.serve_forever()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['setup','unit','run','serve'],nargs='?',default='run');a=p.parse_args()
    if a.mode=='run':run()
    elif a.mode=='serve':serve()
    elif a.mode=='setup':setup()
    else:setup();unit()
