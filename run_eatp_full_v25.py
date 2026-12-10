"""Serial full-budget queue; all twelve models lock before the new test set."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import argparse,ctypes,json,os,shutil,subprocess,sys,time

import eatp_full_common_v25 as c
import run_fault_full_budget_v14 as process_tools

FILES=['eatp_full_common_v25.py','train_eatp_full_main_v25.py','train_eatp_full_lei_v25.py',
       'evaluate_eatp_full_v25.py','run_eatp_full_v25.py']


def setup():
    if (c.STAGE/'plan.json').exists():c.verify();return
    import run_eatp_short_v24 as previous
    previous.verify();old=previous.STAGE
    result=c.read(old/'results.json');review=c.read(old/'independent_review_20261112.json')
    assert review['status']=='passed' and result['confirmation']['selected']['change_pct']<0
    assert result['confirmation']['final']['change_pct']<0
    assert all(v['change_pct']<0 for v in result['confirmation']['selected']['per_seed'].values())
    inputs={}
    def lock(path):inputs[path.relative_to(c.ROOT).as_posix()]=c.sha(path)
    for name in ('eatp_short_v24.py','train_fault_full_budget_v14.py','train_paired_lei_v16.py','v8_lei_adapter.py'):
        lock(c.ROOT/name)
    for name in ('plan.json','results.json','completion_audit.json','independent_review_20261112.json','preflight_gate.json'):
        lock(old/name)
    sources={}
    for seed in (90,91,92):
        for cell in c.CELLS:
            folder=old/'training'/cell/f'seed_{seed}'
            assert c.read(folder/'progress.json')['committed_episode']==300
            sources[f'{cell}/{seed}']=dict(path=str(folder),runtime_sha256=c.sha(folder/'runtime_latest.pth'))
            for name in ('runtime_latest.pth','protocol.json','initial_parameters.json','history.jsonl','validation.jsonl','updates.jsonl'):
                lock(folder/name)
            for ep in (100,200,300):
                cp=folder/f'checkpoints/ep_{ep}';c.verify_bundle(cp)
                lock(cp/'checkpoint_manifest.json')
                for name in c.read(cp/'checkpoint_manifest.json')['files']:lock(cp/name)
    for cell in c.CELLS:
        fixture=old/'preflight/continuous'/cell/'seed_88110'
        lock(fixture/'runtime_latest.pth')
        for ep in (4,8):
            cp=fixture/f'checkpoints/ep_{ep}';c.verify_bundle(cp);lock(cp/'checkpoint_manifest.json')
            for name in c.read(cp/'checkpoint_manifest.json')['files']:lock(cp/name)
    lock(c.ROOT/'experiments/paired_lei_20261108/preflight/continuous/seed_88072/runtime_latest.pth')
    hashes={name:c.sha(c.ROOT/name) for name in FILES}
    c.STAGE.mkdir(parents=True,exist_ok=True);(c.STAGE/'source').mkdir()
    for name in FILES:shutil.copy2(c.ROOT/name,c.STAGE/'source'/name)
    plan=dict(registered_at=time.time(),scope='full-budget fault-family comparison, main and Lei under both EATP interpretations',
        methods=list(c.METHODS),cells=list(c.CELLS),training_seeds=[90,91,92],models=12,episodes_per_model=2000,
        cumulative_training_episodes=24000,prior_main_episodes=1800,new_main_episodes=10200,new_Lei_episodes=12000,
        new_training_episodes=22200,main_continuations=sources,
        continuation='metadata-only migration in a new directory; preserve tensors, optimizers, normalizers, buffers, RNG and 2000-horizon LR; no reset or rewind',
        training_order=[[m,cell,s] for s in (90,91,92) for cell in c.CELLS for m in c.METHODS],
        cases=c.read(old/'plan.json')['cases'],validation_seeds=list(range(83000,83005)),validation_every=100,
        selection_start=1500,selection_end=2000,selection_rule='minimum fixed validation mean in1500..2000; earlier exact tie',
        selection_provenance='transparent local budget rule, not claimed author numeric convergence boundary',
        test_seeds=list(range(85000,85020)),test_lock='all12 complete and both labels locked before opening85000..85019',
        report_labels=['selected','final'],labelled_test_rows=2880,
        identical_checkpoint_reuse=True,primary_comparison='main versus Lei under pickup_prefix; literal control also fully reported',
        architecture_changes=[],Lei_candidate_encoder_or_release_changed=False,
        EATP_author_interpretation_confirmed=False,reserved99001_used=False,
        training_seeds_previously_used_for_pilot=True,new_training_seed_independent_confirmation=False,
        new_instance_independent_test=True,all_results_retained=True,no_performance_pruning=True,
        worker_concurrency=1,full_budget_for_all_models=True,
        preflight=dict(main_new_training_episodes=32,main_validation_schedules=32,main_prior_fixture_episodes_reused=16,
                       Lei_new_training_episodes=24,Lei_validation_schedules=24,Lei_extra_sampling_schedules=1,
                       checks=['metadata-only migration integrity','continued versus uninterrupted exact',
                               'original Lei literal prefix exact','Lei resumed versus continuous exact',
                               'fixed AGV unchanged','candidate density and all EATP channels']),
        uncertainty='crossed paired bootstrap3training seeds and20common instance clusters,6cases fixed; exploratory',
        locked_inputs=inputs,implementation_sha256=hashes)
    c.atomic(c.STAGE/'implementation_hashes.json',hashes);c.atomic(c.STAGE/'plan.json',plan)
    c.atomic(c.STAGE/'plan_lock.json',dict(sha256=c.sha(c.STAGE/'plan.json')))
    target=c.ROOT.parent/'output/完整预算EATP与Lei匹配方案-v25-2026-11-12.md'
    target.write_text('''# 完整预算EATP与Lei匹配方案（v25）

主方法/Lei × 原字面定义/取料前缀 × 训练seed90/91/92，共12个2000回合模型，累计24000回合。主方法6模型从v24完整的300回合训练状态继续到2000，学习率从第1回合就是2000日程；Lei6模型在相同seed下从头训练。新增回合22200（主方法10200、Lei12000）。不把选中的200回合权重当恢复点，不丢弃优化器、归一化、缓存或随机数。

全部源代码与v24输入先锁定。主方法复制完整状态到新目录后只迁移预算与实验元数据，旧v24数据保留；技术预检必须证明迁移续训与不间断训练逐位一致。Lei保留原候选编码、暂存/释放规则及固定SCTA，只同步切换所有EATP相关状态与候选属性。前缀仍为作者未确认的本地解释，原定义保留为完整对照。

顺序为每seed：主方法原定义、Lei原定义、主方法前缀、Lei前缀。仅一个计算进程；所有模型均完成2000回合，不按排名或中间效果删选。

每100回合在83000–83004、六故障工况固定验证，所有条件一致。1500–2000区间按固定验证选模，同时报告第2000回合。这是既有透明的本地选模规则，论文没有给出该数值边界。12模型全部完成并锁定selected/final后，才打开85000–85019新实例测试。2880为标签排程记录数，相同检查点复用物理评估并另外报告唯一排程数；99001保留集不使用。

主方法与Lei在每个语义下使用同一物理仿真、实例生成、预算与评估协议；它们保留各自算法架构。记录TTC、配对胜率、逐seed/逐工况与探索性区间，同时保留全部负结果。训练seed已用于短训筛选，本次只把新实例视为独立测试，不声称进行了全新训练seed确认。

本阶段只覆盖故障场景与Lei，结果不能单独证明整篇论文、全部场景与全部算法整体领先。若后续需要统一版本的其他场景/比较方法，应依据本轮实际结果另行确定受影响范围。
''',encoding='utf8')
    c.verify();print('v25 registered: 12 models x2000; 22200 new episodes',flush=True)


def cached(path):
    try:return c.read(path)
    except (OSError,ValueError):return {}


def data():
    plan=c.read(c.STAGE/'plan.json');models=[];evaluations=[]
    for seed in plan['training_seeds']:
        for cell in c.CELLS:
            for method in c.METHODS:
                folder=c.folder(method,cell,seed);progress=cached(folder/'progress.json');curve=cached(folder/'curve.json')
                if method=='main' and not progress:
                    progress=dict(episode=300,committed_episode=300,status='queued',phase='待续训')
                    curve=cached(Path(plan['main_continuations'][f'{cell}/{seed}']['path'])/'curve.json')
                models.append(dict(method=method,cell=cell,seed=seed,progress=progress,curve=curve))
                evaluations.append(dict(method=method,cell=cell,seed=seed,
                    **cached(c.STAGE/'evaluation'/method/cell/f'seed_{seed}/progress.json')))
    return dict(state=cached(c.STAGE/'pipeline_status.json'),models=models,evaluations=evaluations,
                preflight_main=cached(c.STAGE/'preflight_main.json'),preflight_Lei=cached(c.STAGE/'preflight_Lei.json'),
                result=cached(c.STAGE/'results.json'),time=time.time())


HTML=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>完整预算EATP与Lei · v25</title><style>body{font:15px system-ui,"Microsoft Yahei";background:#f3f6fb;color:#25334c;max-width:1180px;margin:30px auto;padding:0 20px}h1{font-size:27px}section{background:white;border:1px solid #dce4ee;border-radius:12px;padding:22px;margin:18px 0}p{line-height:1.7;color:#64728a}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:10px;border-bottom:1px solid #e7ecf4}progress{width:100%;height:20px;accent-color:#4264dc}.bad{color:#bc3445}canvas{height:280px;width:100%}select{border:1px solid #9dafc9;border-radius:6px;padding:8px;background:white;color:#26344d}</style>
<h1>完整预算EATP语义 · 主方法与Lei匹配对照</h1><p>两方法 × 两语义 × seed90 / 91 / 92，共12模型各2000回合。主方法从完整300回合状态继续，Lei从头训练。累计24000回合，新增22200回合；原定义与取料前缀均保留。</p>
<section><h3 id="current">准备中</h3><p id="stage"></p><p id="error" class="bad"></p><p id="count"></p><progress id="bar" max="24000"></progress><table><thead><tr><th>方法</th><th>语义</th><th>seed</th><th>已提交回合</th><th>当前回合</th><th>PPO更新</th><th>后期选模TTC</th><th>阶段</th></tr></thead><tbody id="models"></tbody></table></section>
<section><h3>固定验证TTC曲线</h3><select id="group"><option value="main/pickup_prefix">主方法 · 取料前缀</option><option value="main/literal">主方法 · 原定义</option><option value="Lei/pickup_prefix">Lei · 取料前缀</option><option value="Lei/literal">Lei · 原定义</option></select><canvas id="curve"></canvas><p>蓝90、橙91、绿92；每100回合覆盖同6工况×5实例。灰色区域为1500–2000选模区间。</p></section>
<section><h3>独立测试</h3><p id="evcount"></p><progress id="evbar" max="2880"></progress><p>12模型全部完成并锁定后才打开85000–85019；同时报告selected/final。相同检查点复用排程，2880是报告标签数量。</p><p>取料前缀仍为未获作者确认的语义解释。本阶段仅检验故障场景与Lei，全部正负结果保留。</p></section><p id="updated"></p>
<script>let latest;const fmt=v=>v==null?'—':Number(v).toLocaleString('zh-CN',{maximumFractionDigits:2}),names={literal:'原定义',pickup_prefix:'取料前缀'};function draw(){if(!latest)return;let key=document.querySelector('#group').value,rows=latest.models.filter(m=>m.method+'/'+m.cell===key),c=document.querySelector('#curve'),w=c.clientWidth,h=280,r=devicePixelRatio||1;c.width=w*r;c.height=h*r;let x=c.getContext('2d');x.scale(r,r);let ps=rows.flatMap(m=>m.curve.validation||[]),max=Math.max(1,...ps.map(p=>p.mean_ttc))*1.05,l=65,t=15,pw=w-l-15,ph=h-t-30;x.fillStyle='#f1f4f8';x.fillRect(l+pw*.75,t,pw*.25,ph);x.font='12px system-ui';for(let i=0;i<=4;i++){let y=t+ph*i/4;x.strokeStyle='#dde5f0';x.beginPath();x.moveTo(l,y);x.lineTo(w-15,y);x.stroke();x.fillStyle='#6b7990';x.fillText(fmt(Math.round(max*(1-i/4))),2,y+4)}for(let e=0;e<=2000;e+=500)x.fillText(e,l+pw*e/2000-10,h-5);rows.forEach((m,i)=>{x.strokeStyle=['#3d6cda','#d98926','#1c9778'][i];x.lineWidth=2;x.beginPath();(m.curve.validation||[]).forEach((v,j)=>{let px=l+pw*v.episode/2000,py=t+ph*(1-v.mean_ttc/max);j?x.lineTo(px,py):x.moveTo(px,py)});x.stroke()})}document.querySelector('#group').onchange=draw;async function update(){try{let d=await(await fetch('/data',{cache:'no-store'})).json();latest=d;let s=d.state;document.querySelector('#current').textContent=s.job||'准备';document.querySelector('#stage').textContent=(s.stage||'')+' · '+(s.status||'');document.querySelector('#error').textContent=s.error||'';let n=d.models.reduce((n,m)=>n+(m.progress.committed_episode||0),0);document.querySelector('#count').textContent=n+' /24000 累计回合（包含已完成短训1800）；本阶段新增 '+Math.max(0,n-1800)+' /22200';document.querySelector('#bar').value=n;document.querySelector('#models').innerHTML=d.models.map(m=>{let p=m.progress,v=p.selected_validation,metric=p.selected_validation_ttc??v?.mean_ttc;return `<tr><td>${m.method}</td><td>${names[m.cell]}</td><td>${m.seed}</td><td>${p.committed_episode||0}/2000</td><td>${p.episode||0}</td><td>${p.updates||0}</td><td>${fmt(metric)}</td><td>${p.status==='complete'?'完成':p.phase||'待运行'}${p.phase==='validation'?' '+p.validation_completed+'/'+p.validation_total:''}</td></tr>`}).join('');let e=d.evaluations.reduce((n,m)=>n+(m.completed||0),0);document.querySelector('#evcount').textContent=e+' /2880 报告标签排程';document.querySelector('#evbar').value=e;document.querySelector('#updated').textContent='最近刷新 '+new Date(d.time*1000).toLocaleString();draw()}catch(e){document.querySelector('#error').textContent=e.message}}update();setInterval(update,5000)</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        try:
            if self.path.split('?')[0]=='/data':body=json.dumps(data(),ensure_ascii=False).encode();kind='application/json'
            elif self.path.split('?')[0]=='/':body=HTML.encode();kind='text/html'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind+'; charset=utf-8');self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        except (ConnectionResetError,BrokenPipeError):pass


def serve():
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    c.atomic(c.STAGE/'live_server.json',dict(pid=os.getpid(),url=f'http://127.0.0.1:{server.server_port}/'))
    server.serve_forever()


def run():
    setup();owner=c.STAGE/'owner.json'
    if owner.exists():assert not process_tools.pid_active(c.read(owner)['pid']),'A controller remains active'
    previous=cached(c.STAGE/'pipeline_status.json')
    assert not previous.get('child_pid') or not process_tools.pid_active(previous['child_pid']),'Prior worker remains active'
    c.atomic(owner,dict(pid=os.getpid(),started=time.time()))
    state=dict(status='running',stage='preflight',controller_pid=os.getpid(),child_pid=None,started=time.time())
    def publish(**kw):state.update(kw,updated=time.time());c.atomic(c.STAGE/'pipeline_status.json',state)
    def job(name,args,receipt,valid):
        c.verify()
        if receipt.exists() and valid(c.read(receipt)):publish(job=name,job_status='reused');return
        logs=c.STAGE/'logs';logs.mkdir(exist_ok=True);stamp=time.time_ns()
        out=logs/f'{name}_{stamp}.out.log';err=logs/f'{name}_{stamp}.err.log'
        env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1',PYTHONUNBUFFERED='1')
        with out.open('wb') as stdout,err.open('wb') as stderr:
            child=subprocess.Popen([sys.executable,'-u',*args],cwd=c.ROOT,env=env,stdout=stdout,stderr=stderr,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            publish(job=name,job_status='running',child_pid=child.pid,stdout=str(out),stderr=str(err))
            while child.poll() is None:publish();time.sleep(3)
        publish(child_pid=None,child_exit_code=child.returncode)
        assert child.returncode==0,f'{name} failed; see {err}'
        assert receipt.exists() and valid(c.read(receipt)),f'{name} receipt invalid'
        c.verify();publish(job_status='complete')
    wake=None
    try:
        if os.name=='nt':
            wake=ctypes.WinDLL('kernel32',use_last_error=True).SetThreadExecutionState
            wake.argtypes=[ctypes.c_uint32];wake.restype=ctypes.c_uint32
            c.atomic(c.STAGE/'power_guard.json',dict(active=bool(wake(0x80000001)),pid=os.getpid()))
        publish()
        job('preflight_main',['train_eatp_full_main_v25.py','preflight'],c.STAGE/'preflight_main.json',lambda r:r.get('status')=='passed')
        job('preflight_Lei',['train_eatp_full_lei_v25.py','preflight'],c.STAGE/'preflight_Lei.json',lambda r:r.get('status')=='passed')
        c.atomic(c.STAGE/'preflight_gate.json',dict(status='passed',main_continuation_exact=True,Lei_resume_exact=True,
                 new_training_episodes=56,validation_schedules=56,extra_sampling_schedules=1))
        publish(stage='continuation_initialization')
        job('initialize_main',['train_eatp_full_main_v25.py','initialize'],c.STAGE/'main_continuation_gate.json',lambda r:r.get('status')=='passed')
        publish(stage='full_training')
        for method,cell,seed in c.read(c.STAGE/'plan.json')['training_order']:
            script='train_eatp_full_main_v25.py' if method=='main' else 'train_eatp_full_lei_v25.py'
            job(f'{method}_{cell}_{seed}',[script,'train','--cell',cell,'--seed',str(seed)],
                c.folder(method,cell,seed)/'progress.json',
                lambda r:r.get('status')=='complete' and r.get('committed_episode')==2000)
        publish(stage='model_lock')
        job('lock',['evaluate_eatp_full_v25.py','lock'],c.STAGE/'evaluation_lock.json',lambda r:r.get('all_twelve_models_complete'))
        publish(stage='independent_test')
        for method,cell,seed in c.read(c.STAGE/'plan.json')['training_order']:
            job(f'eval_{method}_{cell}_{seed}',['evaluate_eatp_full_v25.py','evaluate','--method',method,'--cell',cell,'--seed',str(seed)],
                c.STAGE/'evaluation'/method/cell/f'seed_{seed}/results.json',lambda r:r.get('status')=='complete' and r.get('labelled_schedules')==240)
        publish(stage='report')
        job('report',['evaluate_eatp_full_v25.py','report'],c.STAGE/'results.json',lambda r:r.get('status')=='complete')
        publish(status='complete',stage='complete',finished=time.time(),total_training_episodes=24000,new_training_episodes=22200)
    except BaseException as error:publish(status='failed',error=str(error),finished=time.time());raise
    finally:
        if wake:wake(0x80000000);c.atomic(c.STAGE/'power_guard.json',dict(active=False,released=True,pid=os.getpid()))
        c.atomic(owner,dict(pid=os.getpid(),status=state['status'],finished=time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['setup','run','serve']);a=p.parse_args()
    {'setup':setup,'run':run,'serve':serve}[a.mode]()
