"""Bounded one-factor GAE pilot; no automatic full-budget retraining."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import argparse,ctypes,json,os,re,shutil,subprocess,sys,threading,time
import paired_lei_common_v16 as io
import run_fault_full_budget_v14 as old

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/fault_gae_credit_20261110'
CELLS={'g095':.95,'g099':.99,'g100':1.}
FILES=['fault_gae_credit_v18.py','check_fault_gae_v18.py','report_fault_gae_v18.py','run_fault_gae_v18.py']

def verify():
    old.verify();assert io.sha(STAGE/'plan.json')==io.read(STAGE/'plan_lock.json')['sha256']
    for name,value in io.read(STAGE/'implementation_hashes.json').items():
        assert io.sha(ROOT/name)==value,name
        assert io.sha(STAGE/'source'/name)==value,name
    for rel,value in io.read(STAGE/'plan.json')['locked_inputs'].items():assert io.sha(ROOT/rel)==value,rel

def setup():
    old.audit_training();assert io.read(ROOT/'experiments/paired_lei_20261108/results.json')['status']=='complete'
    STAGE.mkdir(parents=True,exist_ok=True)
    if (STAGE/'plan.json').exists():verify();return
    inputs={}
    for name in ('experiments/fault_full_budget_20261105/plan.json','experiments/paired_lei_20261108/results.json',
                 'experiments/machine_learning_audit_20261110/results.json','audit_machine_learning_v17.py'):
        inputs[name]=io.sha(ROOT/name)
    hashes={name:io.sha(ROOT/name) for name in FILES};(STAGE/'source').mkdir()
    for name in FILES:shutil.copy2(ROOT/name,STAGE/'source'/name)
    plan=dict(registered_at=time.time(),scope='short local GAE sensitivity pilot, not formal reproduction',
        hypothesis='latent Gaussian PDR action space can express most sampled Lei choices; investigate GAE credit allocation before changing decoder',
        variants=CELLS,only_difference='GAE lambda for all3 agents; discounted returns and gamma stay unchanged',
        lambda_provenance='unpublished target-paper setting; local sensitivity definition, not a confirmed author fix',
        backbone='v14 A reference, original machine RMS population, same exact-top learned-PDR ties',
        training_seeds=[87,88,89],order=[[cell,seed] for seed in (87,88,89) for cell in CELLS],
        episodes_per_model=300,models=9,pilot_episodes=2700,learning_rate_schedule_horizon=2000,
        validation_seeds=list(range(76000,76005)),cases=io.read(old.STAGE/'plan.json')['cases'],
        validation_every=100,checkpoint_selection='minimum validation TTC at200 or300; earlier exact tie',
        cell_selection='mean validation TTC at200 and300, averaged across all3 training seeds',
        screen_gate=dict(mean_change_at_most_pct=-3.,worst_seed_change_at_most_pct=2.,
            interpretation='local screening rule, not the paper superiority requirement'),
        candidate_tie_break='lower score then lambda closer to0.95',
        confirmation_seeds=list(range(77000,77005)),confirmation='only selected cell and0.95 baseline, all3seeds, after locks;180 schedules',
        original_test_sets_reused=False,reserved99001_used=False,all_variants_and_negative_results_retained=True,
        full_2000_training_automatic=False,worker_concurrency=1,
        preflight=dict(training_episodes=40,validation_schedules=32,extra_sampling_schedules=1,
            checks=['all3 initializations paired','actual lambda matches all agent attributes and caliber','original0.95 learner prefix exact',
                    'continuous8 versus resumed4+4 exact','all actors and critics updated','unitGaussian density','GAE lambda1 identity']),
        public_configuration_unchanged=['MS1','sigma1','gamma.99','alpha10','WTS5/MS1/AS5','128-64-64','6400/512/8','state/reward/decoder/simulator'],
        locked_inputs=inputs,implementation_sha256=hashes)
    io.atomic(STAGE/'implementation_hashes.json',hashes);io.atomic(STAGE/'plan.json',plan)
    io.atomic(STAGE/'plan_lock.json',dict(sha256=io.sha(STAGE/'plan.json')));verify()

CACHE={};CACHE_LOCK=threading.Lock()
def cached(p):
    try:
        s=p.stat();key=(s.st_mtime_ns,s.st_size)
        with CACHE_LOCK:
            if p not in CACHE or CACHE[p][0]!=key:CACHE[p]=(key,io.read(p))
            return CACHE[p][1]
    except (OSError,ValueError):return {}

def data():
    models=[]
    for seed in (87,88,89):
        for cell,lam in CELLS.items():
            d=STAGE/'training'/cell/f'seed_{seed}'
            models.append(dict(cell=cell,lam=lam,seed=seed,progress=cached(d/'progress.json'),curve=cached(d/'curve.json')))
    return dict(state=cached(STAGE/'pipeline_status.json'),models=models,selection=cached(STAGE/'selection.json'),time=time.time())

HTML=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GAE信用分配机制筛选</title><style>body{background:#f4f6fa;color:#24324b;font:15px system-ui,"Microsoft Yahei";margin:0}main{max-width:1100px;margin:auto;padding:28px}section{background:white;border:1px solid #dfe5ef;border-radius:12px;padding:20px;margin:18px 0}h1{font-size:25px}h2{font-size:18px}p{color:#607089;line-height:1.7}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:11px;border-bottom:1px solid #edf0f5}progress{width:100%;height:22px;accent-color:#356edb}.bad{color:#b72f38}</style><main><h1>GAE信用分配 · 单因素机制筛选</h1><p>lambda=0.95 /0.99 /1.0，各用新seed87/88/89训练300回合，共9模型2700回合。其余公开方法配置冻结。此轮是本地GAE敏感性实验，不是已确认修复或正式2000回合复现。</p><section><h2 id="current">读取中</h2><p id="stage"></p><p id="error" class="bad"></p><p id="count"></p><progress id="bar" max="2700"></progress><table><thead><tr><th>lambda</th><th>seed</th><th>回合</th><th>更新</th><th>验证最优</th><th>200/300选模</th><th>阶段</th></tr></thead><tbody id="rows"></tbody></table></section><section><h2>事先固定的判定</h2><p>按200及300回合验证均值、跨3训练seed评分；均值降低至少3%，任一seed退化不超过2%才晋级。全部9模型跑完后决定候选，再打开新确认实例。无候选通过则停止于报告，不自动加长训练。技术预检40回合、32次验证及1次采样另计。</p><pre id="selection"></pre></section><p id="updated"></p></main><script>const fmt=v=>v==null?'—':Number(v).toLocaleString('zh-CN',{maximumFractionDigits:2});async function update(){try{let d=await(await fetch('/data',{cache:'no-store'})).json(),s=d.state;document.getElementById('current').textContent=s.job||'准备';document.getElementById('stage').textContent=(s.stage||'')+' · '+(s.status||'');document.getElementById('error').textContent=s.error||'';let n=d.models.reduce((n,m)=>n+(m.progress.episode||0),0);document.getElementById('count').textContent=n+' /2700 筛选训练回合';document.getElementById('bar').value=n;document.getElementById('rows').innerHTML=d.models.map(m=>{let p=m.progress;return `<tr><td>${m.lam}</td><td>${m.seed}</td><td>${p.episode||0}/300</td><td>${p.updates||0}</td><td>${fmt(p.best_validation_ttc)}</td><td>${fmt(p.selected_validation_ttc)}</td><td>${p.status==='complete'?'完成':p.phase||'待运行'}${p.phase==='validation'?' '+p.validation_completed+'/'+p.validation_total:''}</td></tr>`}).join('');document.getElementById('selection').textContent=d.selection.status?'候选：'+(d.selection.selected_cell||'无候选通过')+'\n'+JSON.stringify(d.selection.comparisons,null,2):'全部模型结束后评分';document.getElementById('updated').textContent='页面更新 '+new Date(d.time*1000).toLocaleString()}catch(e){document.getElementById('error').textContent=e.message}}update();setInterval(update,5000)</script></html>'''

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        if self.path.split('?')[0]=='/data':payload=json.dumps(data(),ensure_ascii=False).encode();kind='application/json'
        elif self.path.split('?')[0]=='/':payload=HTML.encode();kind='text/html'
        else:self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',kind+'; charset=utf-8');self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)

def serve():
    s=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    io.atomic(STAGE/'live_server.json',dict(pid=os.getpid(),port=s.server_port,url=f'http://127.0.0.1:{s.server_port}/'));s.serve_forever()

def run():
    setup();owner=STAGE/'owner.json'
    if owner.exists():assert not old.pid_active(io.read(owner)['pid']),'Controller already active'
    previous=cached(STAGE/'pipeline_status.json');assert not previous.get('child_pid') or not old.pid_active(previous['child_pid'])
    io.atomic(owner,dict(pid=os.getpid(),started=time.time()))
    state=dict(status='running',stage='preflight',controller_pid=os.getpid(),child_pid=None,started=time.time(),updated=time.time())
    def publish(**kw):state.update(kw,updated=time.time());io.atomic(STAGE/'pipeline_status.json',state)
    def job(name,args,path,valid):
        verify()
        if path.exists() and valid(io.read(path)):publish(job=name,job_status='reused');return
        logs=STAGE/'logs';logs.mkdir(exist_ok=True);stamp=time.time_ns();out=logs/f'{name}_{stamp}.out.log';err=logs/f'{name}_{stamp}.err.log'
        env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1',PYTHONUNBUFFERED='1')
        with out.open('wb') as stdout,err.open('wb') as stderr:
            p=subprocess.Popen([sys.executable,'-u',*args],cwd=ROOT,env=env,stdout=stdout,stderr=stderr,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            publish(job=name,job_status='running',child_pid=p.pid,stdout=str(out),stderr=str(err))
            while p.poll() is None:publish();time.sleep(3)
        publish(child_pid=None,job_exit_code=p.returncode)
        assert p.returncode==0,f'{name} failed; see {err}'
        assert path.exists() and valid(io.read(path)),f'{name} receipt invalid'
        verify();publish(job_status='complete')
    wake=None
    try:
        if os.name=='nt':
            wake=ctypes.WinDLL('kernel32',use_last_error=True).SetThreadExecutionState;wake.argtypes=[ctypes.c_uint32];wake.restype=ctypes.c_uint32
            active=bool(wake(0x80000001));io.atomic(STAGE/'power_guard.json',dict(active=active,pid=os.getpid()))
        publish()
        job('preflight',['check_fault_gae_v18.py'],STAGE/'preflight_gate.json',lambda r:r.get('status')=='passed')
        publish(stage='pilot_training')
        for seed in (87,88,89):
            for cell in CELLS:
                job(f'{cell}_{seed}',['fault_gae_credit_v18.py','--cell',cell,'--seed',str(seed)],STAGE/'training'/cell/f'seed_{seed}/progress.json',
                    lambda r:r.get('status')=='complete' and r.get('committed_episode')==300)
        publish(stage='screening')
        job('screen',['report_fault_gae_v18.py','screen'],STAGE/'selection.json',lambda r:r.get('status')=='complete')
        selected=io.read(STAGE/'selection.json')['selected_cell']
        if selected:
            publish(stage='confirmation')
            for cell in ('g095',selected):
                for seed in (87,88,89):
                    job(f'confirm_{cell}_{seed}',['report_fault_gae_v18.py','confirm','--cell',cell,'--seed',str(seed)],
                        STAGE/'confirmation'/cell/f'seed_{seed}/results.json',lambda r:r.get('status')=='complete' and len(r['rows'])==30)
        publish(stage='report')
        job('report',['report_fault_gae_v18.py','report'],STAGE/'results.json',lambda r:r.get('status')=='complete')
        publish(status='complete',stage='complete',formal_2000_training_started=False,pilot_episodes=2700,all_variants_retained=True,finished=time.time())
    except BaseException as error:publish(status='failed',error=str(error),finished=time.time());raise
    finally:
        if wake:wake(0x80000000);io.atomic(STAGE/'power_guard.json',dict(active=False,released=True,pid=os.getpid()))
        io.atomic(owner,dict(pid=os.getpid(),status=state['status'],finished=time.time()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['setup','run','serve'],default='run',nargs='?');a=p.parse_args()
    if a.mode=='setup':setup()
    elif a.mode=='serve':serve()
    else:run()
