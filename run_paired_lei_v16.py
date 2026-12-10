"""Serial matched-Lei training and all-checkpoints-locked paired evaluation."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import argparse,ctypes,json,math,os,shutil,subprocess,sys,threading,time
import paired_lei_common_v16 as c
import main_followup_common_v15 as prior
import run_fault_full_budget_v14 as old

FILES=['paired_lei_common_v16.py','train_paired_lei_v16.py','check_paired_lei_v16.py','evaluate_paired_lei_v16.py','run_paired_lei_v16.py']

def setup():
    prior.verify();old.audit_training()
    assert c.read(c.MAIN/'pipeline_status.json')['status']=='complete'
    assert c.read(prior.STAGE/'results.json')['status']=='complete'
    c.STAGE.mkdir(parents=True,exist_ok=True)
    if (c.STAGE/'plan.json').exists():c.verify();return
    assert not (c.STAGE/'training').exists()
    deps=dict(c.read(prior.STAGE/'plan.json')['locked_dependencies'])
    def lock(p):deps[p.relative_to(c.ROOT).as_posix()]=c.sha(p)
    for p in (prior.STAGE/'results.json',prior.STAGE/'plan.json',prior.STAGE/'implementation_hashes.json',c.MAIN/'results.json'):lock(p)
    main=c.read(c.MAIN/'evaluation_lock.json')['models']
    for model in main.values():
        folder=Path(model['model_path']);c.verify_bundle(folder);lock(folder/'checkpoint_manifest.json')
        for name in c.read(folder/'checkpoint_manifest.json')['files']:lock(folder/name)
    hashes={name:c.sha(c.ROOT/name) for name in FILES}
    plan=dict(registered_at=time.time(),scope='fault main A/B versus Lei with matched training seeds and evaluation protocol',
        rationale='v15 found no confirmed new semantic conflict; MS removal inconsistent, B not stably superior. Replace single-seed Lei diagnosis with matched comparison.',
        main_primary='A frozen reference',main_secondary='B frozen RMS population candidate; not promoted using test results',
        main_models=main,training_seeds=[84,85,86],training_order=[84,85,86],episodes_per_model=2000,
        additional_models=3,additional_training_episodes=6000,main_training_episodes_added=0,
        cases=c.read(c.MAIN/'plan.json')['cases'],validation_seeds=c.read(c.MAIN/'plan.json')['validation_seeds'],
        validation_every=100,selection_start=1500,selection_end=2000,selection_rule='minimum validation mean TTC in fixed late interval; earliest exact tie',
        selection_provenance='same local late-interval rule as main v14, not claimed author numeric boundary',
        report_labels=['selected','final'],evaluation_seeds=list(range(73000,73020)),
        evaluation_lock='lock all9models and both checkpoint labels before opening73000-73019',
        reference_Lei_definition=c.read(c.ROOT/'experiments/v8_followup_20261102/comparison/Lei/breakdown/seed_50/protocol.json')['HIERARCHICAL_DEFINITION'],
        algorithm_changes=[],training_protocol_changes=['shared validation instances','shared checkpoint selection interval','new independent training seeds'],
        budget_rule='all3 seeds run2000; no performance pruning; different algorithms retain their own action spaces and update counts',
        preflight=dict(training_episodes=24,validation_schedules=16,extra_sampling_schedules=1,excluded_from_formal_budget=True,
            checks=['original learner prefix exact','8 continuous versus4+4 resume exact','all3 learned actors and critics update','fixed AGV unchanged','sampling density reconstruction']),
        worker_concurrency=1,uncertainty='crossed paired bootstrap3training seeds and20shared instance clusters;6cases fixed;20000draws, seed2026110816; exploratory',
        reserved_99001_99020_used=False,locked_dependencies=deps,implementation_sha256=hashes)
    (c.STAGE/'source').mkdir()
    for name in FILES:shutil.copy2(c.ROOT/name,c.STAGE/'source'/name)
    c.atomic(c.STAGE/'implementation_hashes.json',hashes);c.atomic(c.STAGE/'plan.json',plan)
    c.atomic(c.STAGE/'plan_lock.json',dict(sha256=c.sha(c.STAGE/'plan.json')));c.verify()

def audit():
    c.verify()
    for seed in (84,85,86):
        d=c.STAGE/'training'/f'seed_{seed}'
        h=[json.loads(x) for x in (d/'history.jsonl').read_text(encoding='utf8').splitlines()]
        assert [r['episode'] for r in h]==list(range(1,2001)) and all(r['done'] and math.isfinite(r['ttc']) for r in h)
        v=[json.loads(x) for x in (d/'validation.jsonl').read_text(encoding='utf8').splitlines()]
        assert [r['episode'] for r in v]==list(range(100,2001,100)) and all(len(r['rows'])==30 for r in v)
        for label in ('selected','final'):
            ref=c.read(d/'selection.json')['refs'][label];assert ref is not None;c.verify_bundle(d/ref['path'])

def evaluation_lock():
    audit();models=dict(c.read(c.STAGE/'plan.json')['main_models'])
    for seed in (84,85,86):
        folder=c.STAGE/'training'/f'seed_{seed}';selection=c.read(folder/'selection.json')
        assert selection['status']=='complete'
        for label in ('selected','final'):
            r=selection['refs'][label];p=folder/r['path'];assert c.sha(p/'checkpoint_manifest.json')==r['manifest_sha256']
            models[f'Lei/{seed}/{label}']=dict(model_path=str(p),manifest_sha256=r['manifest_sha256'])
    lock=dict(models=models,plan_sha256=c.sha(c.STAGE/'plan.json'))
    if (c.STAGE/'evaluation_lock.json').exists():assert c.read(c.STAGE/'evaluation_lock.json')==lock
    else:c.atomic(c.STAGE/'evaluation_lock.json',lock)

CACHE={};CACHE_LOCK=threading.Lock()
def cached(p):
    try:
        st=p.stat();key=(st.st_mtime_ns,st.st_size)
        with CACHE_LOCK:
            if p not in CACHE or CACHE[p][0]!=key:CACHE[p]=(key,c.read(p))
            return CACHE[p][1]
    except (OSError,ValueError):return {}

def data():
    rows=[dict(seed=s,progress=cached(c.STAGE/'training'/f'seed_{s}/progress.json'),curve=cached(c.STAGE/'training'/f'seed_{s}/curve.json')) for s in (84,85,86)]
    ev=[dict(method=m,seed=s,label=l,**cached(c.STAGE/'evaluation'/l/m/f'seed_{s}/progress.json')) for s in (84,85,86) for m in ('A','B','Lei') for l in ('selected','final')]
    return dict(state=cached(c.STAGE/'pipeline_status.json'),preflight=cached(c.STAGE/'preflight_gate.json'),training=rows,evaluation=ev,time=time.time())

HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>主方法与Lei匹配对照</title><style>body{background:#f4f6fa;color:#23324c;font:15px system-ui,"Microsoft Yahei";margin:0}main{max-width:1100px;margin:auto;padding:28px}section{background:white;padding:20px;border:1px solid #dfe5ef;border-radius:12px;margin:18px 0}h1{font-size:25px}h2{font-size:18px}p{color:#607089;line-height:1.7}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:12px;border-bottom:1px solid #edf0f5}progress{width:100%;height:22px;accent-color:#356edc}.bad{color:#b72e38}canvas{width:100%;height:280px}</style><main><h1>故障主方法与Lei · 三训练seed匹配对照</h1><p>复用冻结的主方法A/B六模型。新增Lei84 → Lei85 → Lei86，各2000回合。共同验证与1500–2000后期选模，全部锁定后在新实例统一评估；同时报告第2000回合。</p><section><h2 id="current">读取中</h2><p id="stage"></p><p id="error" class="bad"></p><p id="count"></p><progress id="progress" max="6000"></progress><table><thead><tr><th>Lei训练seed</th><th>回合</th><th>更新</th><th>后期验证选模</th><th>阶段</th></tr></thead><tbody id="rows"></tbody></table><p>技术预检24回合及额外采样另计；仅一个计算进程，不按效果提前停训或删除seed。</p></section><section><h2>固定验证TTC曲线（蓝84、橙85、绿86）</h2><canvas id="curve"></canvas><p>每100回合：6工况×5固定实例。训练中TTC的实例会变化，不用于方法间比较。</p></section><section><h2>新实例评估</h2><p id="evCount"></p><progress id="ev" max="2160"></progress><p>三方法A/B/Lei × 三训练seed × selected/final。相同检查点复用确定性结果；原99001–99020保留不用。</p></section><p id="updated"></p></main><script>const fmt=v=>v==null?'—':Number(v).toLocaleString('zh-CN',{maximumFractionDigits:2});function draw(rows){let c=document.getElementById('curve'),w=c.clientWidth,h=280,r=devicePixelRatio||1;c.width=w*r;c.height=h*r;let x=c.getContext('2d');x.scale(r,r);let all=rows.flatMap(m=>m.curve.validation||[]),max=Math.max(1,...all.map(v=>v.mean_ttc))*1.05,l=65,b=30,t=15,pw=w-l-15,ph=h-b-t;x.font='12px system-ui';x.fillStyle='#f3f7fd';x.fillRect(l+pw*.75,t,pw*.25,ph);x.fillStyle='#718099';x.strokeStyle='#dde4ef';for(let i=0;i<=4;i++){let y=t+ph*i/4;x.beginPath();x.moveTo(l,y);x.lineTo(w-15,y);x.stroke();x.fillText(fmt(Math.round(max*(1-i/4))),3,y+4)}for(let i=0;i<=2000;i+=500)x.fillText(i,l+pw*i/2000-10,h-5);rows.forEach((m,i)=>{x.strokeStyle=['#346fdf','#d98c18','#168771'][i];x.lineWidth=2;x.beginPath();(m.curve.validation||[]).forEach((v,j)=>{let px=l+pw*v.episode/2000,py=t+ph*(1-v.mean_ttc/max);j?x.lineTo(px,py):x.moveTo(px,py)});x.stroke()});if(!all.length)x.fillText('第100回合验证后出现首个数据点',l+30,t+ph/2)}async function update(){try{let d=await(await fetch('/data',{cache:'no-store'})).json(),s=d.state;document.getElementById('current').textContent=s.job||'准备';document.getElementById('stage').textContent=(s.stage||'')+' · '+(s.status||'');document.getElementById('error').textContent=s.error||'';let n=d.training.reduce((n,m)=>n+(m.progress.episode||0),0);document.getElementById('count').textContent=n+' / 6000 正式训练回合';document.getElementById('progress').value=n;document.getElementById('rows').innerHTML=d.training.map(m=>{let p=m.progress,v=p.selected_validation;return `<tr><td>${m.seed}</td><td>${p.episode||0}/2000</td><td>${p.updates||0}</td><td>${v?fmt(v.mean_ttc)+' @'+v.episode:'—'}</td><td>${p.status==='complete'?'完成':p.phase||'待运行'}${p.phase==='validation'?' '+p.validation_completed+'/'+p.validation_total:''}</td></tr>`}).join('');let e=d.evaluation.reduce((n,r)=>n+(r.completed||0),0);document.getElementById('evCount').textContent=e+' /2160 个报告口径排程';document.getElementById('ev').value=e;document.getElementById('updated').textContent='页面更新 '+new Date(d.time*1000).toLocaleString();draw(d.training)}catch(e){document.getElementById('error').textContent=e.message}}update();setInterval(update,5000)</script></html>'''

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
    c.atomic(c.STAGE/'live_server.json',dict(pid=os.getpid(),port=s.server_port,url=f'http://127.0.0.1:{s.server_port}/'));s.serve_forever()

def run():
    setup();owner=c.STAGE/'owner.json'
    if owner.exists():assert not old.pid_active(c.read(owner)['pid']),'Controller already running'
    before=cached(c.STAGE/'pipeline_status.json');assert not before.get('child_pid') or not old.pid_active(before['child_pid'])
    c.atomic(owner,dict(pid=os.getpid(),started=time.time()))
    state=dict(status='running',stage='preflight',controller_pid=os.getpid(),child_pid=None,started=time.time(),updated=time.time())
    def publish(**kw):state.update(kw,updated=time.time());c.atomic(c.STAGE/'pipeline_status.json',state)
    def job(name,args,receipt,valid):
        c.verify()
        if receipt.exists() and valid(c.read(receipt)):publish(job=name,job_status='reused');return
        logs=c.STAGE/'logs';logs.mkdir(exist_ok=True);stamp=time.time_ns()
        out=logs/f'{name}_{stamp}.out.log';err=logs/f'{name}_{stamp}.err.log'
        env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1',PYTHONUNBUFFERED='1')
        with out.open('wb') as stdout,err.open('wb') as stderr:
            p=subprocess.Popen([sys.executable,'-u',*args],cwd=c.ROOT,env=env,stdout=stdout,stderr=stderr,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            publish(job=name,job_status='running',child_pid=p.pid,stdout=str(out),stderr=str(err))
            while p.poll() is None:publish();time.sleep(3)
        publish(child_pid=None,job_exit_code=p.returncode)
        assert p.returncode==0,f'{name} failed; see {err}'
        assert receipt.exists() and valid(c.read(receipt)),f'{name} receipt invalid'
        c.verify();publish(job_status='complete')
    wake=None
    try:
        if os.name=='nt':
            wake=ctypes.WinDLL('kernel32',use_last_error=True).SetThreadExecutionState;wake.argtypes=[ctypes.c_uint32];wake.restype=ctypes.c_uint32
            active=bool(wake(0x80000001));c.atomic(c.STAGE/'power_guard.json',dict(active=active,pid=os.getpid()))
        publish()
        job('preflight',['check_paired_lei_v16.py'],c.STAGE/'preflight_gate.json',lambda r:r.get('status')=='passed')
        publish(stage='training')
        for seed in (84,85,86):
            job(f'Lei_{seed}',['train_paired_lei_v16.py','--seed',str(seed)],c.STAGE/'training'/f'seed_{seed}/progress.json',
                lambda r:r.get('status')=='complete' and r.get('committed_episode')==2000)
        evaluation_lock();publish(stage='evaluation')
        for seed in (84,85,86):
            for method in ('A','B','Lei'):
                for label in ('selected','final'):
                    job(f'eval_{method}_{seed}_{label}',['evaluate_paired_lei_v16.py','evaluate','--method',method,'--seed',str(seed),'--checkpoint',label],
                        c.STAGE/'evaluation'/label/method/f'seed_{seed}/results.json',lambda r:r.get('status')=='complete' and len(r['rows'])==120)
        publish(stage='report')
        job('report',['evaluate_paired_lei_v16.py','report'],c.STAGE/'results.json',lambda r:r.get('status')=='complete')
        audit();publish(status='complete',stage='complete',job_status='complete',additional_Lei_training_episodes=6000,
            main_training_episodes_added=0,all_seeds_retained=True,finished=time.time())
    except BaseException as error:publish(status='failed',error=str(error),finished=time.time());raise
    finally:
        if wake:wake(0x80000000);c.atomic(c.STAGE/'power_guard.json',dict(active=False,released=True,pid=os.getpid()))
        c.atomic(owner,dict(pid=os.getpid(),status=state['status'],finished=time.time()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['setup','run','serve'],default='run',nargs='?');a=p.parse_args()
    if a.mode=='setup':setup()
    elif a.mode=='serve':serve()
    else:run()
