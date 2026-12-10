"""One-worker recoverable queue and read-only live view for the EATP pilot."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import argparse,ctypes,json,os,shutil,subprocess,sys,time
import paired_lei_common_v16 as io
import run_fault_full_budget_v14 as old

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/eatp_short_training_20261111'
FILES=['eatp_short_v24.py','check_eatp_short_v24.py','report_eatp_short_v24.py','run_eatp_short_v24.py']


def verify():
    old.verify()
    plan=io.read(STAGE/'plan.json');assert io.sha(STAGE/'plan.json')==io.read(STAGE/'plan_lock.json')['sha256']
    for name,digest in plan['implementation_sha256'].items():assert io.sha(ROOT/name)==digest==io.sha(STAGE/'source'/name)
    for name,digest in plan['locked_inputs'].items():assert io.sha(ROOT/name)==digest,name


def setup():
    if (STAGE/'plan.json').exists():verify();return
    evidence=io.read(ROOT/'experiments/eatp_semantics_20261111/results.json')
    assert evidence['prefix_short_training_nominated'] and evidence['nominee']=='pickup_prefix'
    assert io.read(ROOT/'experiments/eatp_semantics_20261111/completion_audit.json')['status']=='passed'
    STAGE.mkdir(parents=True,exist_ok=True);(STAGE/'source').mkdir()
    hashes={name:io.sha(ROOT/name) for name in FILES}
    for name in FILES:shutil.copy2(ROOT/name,STAGE/'source'/name)
    inputs={name:io.sha(ROOT/name) for name in ('train_fault_full_budget_v14.py','experiments/eatp_semantics_20261111/plan.json',
            'experiments/eatp_semantics_20261111/results.json','experiments/eatp_semantics_20261111/completion_audit.json')}
    plan=dict(registered_at=time.time(),scope='paired short training of an explicit local EATP interpretation',
        cells=['literal','pickup_prefix'],training_seeds=[90,91,92],
        order=[[c,s] for s in (90,91,92) for c in ('literal','pickup_prefix')],models=6,episodes_per_model=300,
        training_episodes=1800,learning_rate_horizon=2000,initialization='same per-role initial tensors within each seed; fresh actors/critics/optimizers/norms',
        only_semantic_difference='EATP in SF4/SF5/SF6, critic and candidate SEAT, consistently; rest of v14 A unchanged',
        author_EATP_interpretation_confirmed=False,
        cases=io.read(ROOT/'experiments/fault_full_budget_20261105/plan.json')['cases'],
        validation_every=100,validation_seeds=list(range(83000,83005)),validation_schedules=540,
        score_rule='mean validation TTC at200 and300 across all3 seeds',
        checkpoint_rule='minimum fixed validation TTC among200/300, earlier exact tie; final300 also reported',
        screen_gate=dict(mean_change_pct_at_most=-3.,worst_seed_change_pct_at_most=2.),
        confirmation_seeds=list(range(84000,84005)),
        confirmation='open only after all6 models and screen gate; both variants, all3 seeds, selected and final; identical checkpoints reused',
        preflight=dict(training_episodes=32,validation_schedules=24,extra_sampling_schedules=1,
            paired_initialization=True,resume_exact=True,original_literal_training_prefix_exact=True,
            all_networks_update=True,semantic_fields_and_caliber_correct=True),
        public_settings_unchanged=['128-64-64','TS5/MS1/AS5','sigma1','gamma.99','alpha10','MUC6400/batch512/reuse8',
                                   'state dimensions/reward/masks/release/simulator','PROB refresh after MUC update'],
        training_instance_protocol='same ProblemCycle seed and refresh rule; update times may differ between trajectories',
        concurrency=1,all_results_retained=True,full2000_training_automatic=False,
        comparisons_to_Lei_deferred_until_matched_retraining=True,reserved99001_used=False,
        locked_inputs=inputs,implementation_sha256=hashes)
    io.atomic(STAGE/'implementation_hashes.json',hashes);io.atomic(STAGE/'plan.json',plan)
    io.atomic(STAGE/'plan_lock.json',dict(sha256=io.sha(STAGE/'plan.json')))
    target=ROOT.parent/'output/EATP一致定义从头短训方案-v24-2026-11-11.md'
    target.write_text('''# EATP一致定义从头短训方案（v24）

v23取料前缀通过预登记筛选后，新增独立的从头短训验证。原式(6)字面解释与取料前缀各用seed90、91、92训练300回合，共6个模型1800回合。按seed、原定义、前缀的顺序串行运行；全部正负结果保留。

每个模型从头建立actor、critic、优化器和归一化统计；同一seed两条件逐角色初始化相同。公共状态维度、网络128-64-64、奖励alpha=10、TS/MS/AS=5/1/5、sigma=1、gamma=.99及6400/512/8保持一致。EATP在SF4、SF5、SF6、critic与SEAT候选列同步使用同一语义。前缀仍是未获作者确认的本地解释，不称为已确认论文修复。

每100回合用新实例83000–83004覆盖六故障工况固定验证，完整保存曲线。学习率采用2000回合日程的前300回合，不用300回合冒充正式预算。主评分是200及300回合验证TTC均值，再跨三个训练seed平均；检查点在200/300中按固定验证选定，同时强制报告第300回合。

筛选需前缀均值至少降低3%、任一seed退化不超过2%。只有全部六模型结束并通过门槛，才打开84000–84004确认实例，评估两条件三个seed的选定检查点及第300回合。相同检查点复用排程并明确标签，不能算作额外独立评估。原测试集及99001保留集不用于本轮选模。

预检另计32训练回合、24次验证与1次采样，要求连续与断点恢复逐位相同、原控制训练前缀相同、全部网络实际更新、保存/加载语义一致、状态与SEAT一致及单位高斯密度正确。未通过预检不得开始短训。

本轮仅回答新语义从头训练后能否稳定改善主方法，不修改Lei或其他基线，不据旧Lei数值做跨实例排名。后续只有结果支持才制定完整预算与同定义Lei匹配重训；正式2000回合不自动启动。
''',encoding='utf8')
    verify();print('v24 registered: 6 fresh models, 1800 pilot episodes',flush=True)


def cached(p):
    try:return io.read(p)
    except (OSError,ValueError):return {}


def data():
    models=[]
    for seed in (90,91,92):
        for cell in ('literal','pickup_prefix'):
            folder=STAGE/'training'/cell/f'seed_{seed}'
            models.append(dict(cell=cell,seed=seed,progress=cached(folder/'progress.json'),curve=cached(folder/'curve.json')))
    return dict(state=cached(STAGE/'pipeline_status.json'),models=models,selection=cached(STAGE/'selection.json'),time=time.time())


HTML=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EATP从头短训 · v24</title><style>body{font:15px system-ui,"Microsoft Yahei";background:#f3f6fb;color:#25334c;max-width:1150px;margin:30px auto;padding:0 22px}section{background:white;border:1px solid #dce3ee;padding:22px;border-radius:12px;margin:18px 0}h1{font-size:27px}p{line-height:1.7;color:#66748c}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:12px;border-bottom:1px solid #e4eaf3}progress{width:100%;height:19px;accent-color:#4563db}.bad{color:#bd3446}svg{width:100%;height:260px;background:#fafcff;border:1px solid #e4eaf3;border-radius:8px}small{color:#738199}</style>
<h1>EATP一致定义 · 从头短训验证</h1><p>原定义 / 取料前缀 × 新seed90 / 91 / 92 × 300回合，共6模型1800回合。各自建立归一化统计，保持公开网络、奖励、TS/MS/AS=5/1/5及σ=1。前缀为本地语义解释，尚非作者确认定义。</p>
<section><h3 id="current">准备中</h3><p id="stage"></p><p class="bad" id="error"></p><p id="count"></p><progress id="bar" max="1800"></progress><table><thead><tr><th>定义</th><th>seed</th><th>已提交回合</th><th>当前回合</th><th>PPO更新</th><th>验证最优TTC</th><th>阶段</th></tr></thead><tbody id="rows"></tbody></table></section>
<section><h3>固定验证曲线</h3><svg id="chart" viewBox="0 0 1000 260"></svg><p><small>每100回合验证六工况×5实例；红色为原定义，蓝色为前缀，不同线型表示seed。完整模型结束后才按预登记规则筛选。</small></p></section>
<section><h3>筛选与独立确认</h3><p>以第200/300回合验证均值、跨3seed评分；均值下降至少3%，任一seed退化不超过2%才进入新实例确认。第300回合结果同时报告，全部结果保留。正式2000回合重训不自动开始。</p><pre id="selection"></pre></section><p id="updated"></p>
<script>const names={literal:'原定义',pickup_prefix:'取料前缀'},fmt=v=>v==null?'—':Number(v).toLocaleString('zh-CN',{maximumFractionDigits:2});async function update(){try{let d=await(await fetch('/data',{cache:'no-store'})).json(),s=d.state;document.querySelector('#current').textContent=s.job||'预检准备';document.querySelector('#stage').textContent=(s.stage||'')+' · '+(s.status||'');document.querySelector('#error').textContent=s.error||'';let n=d.models.reduce((n,m)=>n+(m.progress.committed_episode||0),0);document.querySelector('#count').textContent=n+' / 1800 已提交短训回合（技术预检另计）';document.querySelector('#bar').value=n;document.querySelector('#rows').innerHTML=d.models.map(m=>{let p=m.progress;return `<tr><td>${names[m.cell]}</td><td>${m.seed}</td><td>${p.committed_episode||0}/300</td><td>${p.episode||0}</td><td>${p.updates||0}</td><td>${fmt(p.best_validation_ttc)}</td><td>${p.status==='complete'?'完成':p.phase||'待运行'}${p.phase==='validation'?' '+p.validation_completed+'/'+p.validation_total:''}</td></tr>`}).join('');let points=d.models.flatMap(m=>m.curve.validation||[]),out='<line x1="55" x2="970" y1="225" y2="225" stroke="#bcc8da"/>';if(points.length){let lo=Math.min(...points.map(p=>p.mean_ttc)),hi=Math.max(...points.map(p=>p.mean_ttc));if(hi-lo<1){hi+=1;lo-=1}out+=`<text x="5" y="25" font-size="13" fill="#6c7b94">${Math.round(hi)}</text><text x="5" y="225" font-size="13" fill="#6c7b94">${Math.round(lo)}</text>`;d.models.forEach(m=>{let ps=m.curve.validation||[],color=m.cell==='literal'?'#d96465':'#4165dc',dash=m.seed===90?'':m.seed===91?'8 4':'3 4';let xy=ps.map(p=>[55+p.episode/300*900,225-(p.mean_ttc-lo)/(hi-lo)*200]);out+=`<polyline fill="none" stroke="${color}" stroke-width="2.5" stroke-dasharray="${dash}" points="${xy.map(p=>p.join(',')).join(' ')}"/>`;out+=xy.map(p=>`<circle cx="${p[0]}" cy="${p[1]}" r="4" fill="${color}"/>`).join('')})}for(let e of [100,200,300])out+=`<text x="${55+e/300*900}" y="250" font-size="13" fill="#6c7b94">${e}</text>`;document.querySelector('#chart').innerHTML=out;document.querySelector('#selection').textContent=d.selection.status?JSON.stringify({screen_passed:d.selection.screen_passed,change_pct:d.selection.change_pct,seed_changes_pct:d.selection.seed_changes_pct},null,2):'全部六模型完成后计算';document.querySelector('#updated').textContent='最近刷新：'+new Date(d.time*1000).toLocaleString()}catch(e){document.querySelector('#error').textContent=e.message}}update();setInterval(update,5000)</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        if self.path.split('?')[0]=='/data':body=json.dumps(data(),ensure_ascii=False).encode();kind='application/json'
        elif self.path.split('?')[0]=='/':body=HTML.encode();kind='text/html'
        else:self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',kind+'; charset=utf-8');self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)


def serve():
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    io.atomic(STAGE/'live_server.json',dict(pid=os.getpid(),url=f'http://127.0.0.1:{server.server_port}/',port=server.server_port))
    server.serve_forever()


def run():
    setup();owner=STAGE/'owner.json'
    if owner.exists():assert not old.pid_active(io.read(owner)['pid']),'Existing controller remains active'
    previous=cached(STAGE/'pipeline_status.json');assert not previous.get('child_pid') or not old.pid_active(previous['child_pid'])
    io.atomic(owner,dict(pid=os.getpid(),started=time.time()))
    state=dict(status='running',stage='preflight',controller_pid=os.getpid(),child_pid=None,started=time.time())
    def publish(**kw):state.update(kw,updated=time.time());io.atomic(STAGE/'pipeline_status.json',state)
    def job(name,args,receipt,valid):
        verify()
        if receipt.exists() and valid(io.read(receipt)):publish(job=name,job_status='reused');return
        logs=STAGE/'logs';logs.mkdir(exist_ok=True);stamp=time.time_ns()
        stdout_path=logs/f'{name}_{stamp}.out.log';stderr_path=logs/f'{name}_{stamp}.err.log'
        env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1',PYTHONUNBUFFERED='1')
        with stdout_path.open('wb') as stdout,stderr_path.open('wb') as stderr:
            child=subprocess.Popen([sys.executable,'-u',*args],cwd=ROOT,env=env,stdout=stdout,stderr=stderr,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            publish(job=name,job_status='running',child_pid=child.pid,stdout=str(stdout_path),stderr=str(stderr_path))
            while child.poll() is None:publish();time.sleep(3)
        publish(child_pid=None,child_exit_code=child.returncode)
        assert child.returncode==0,f'{name} failed; see {stderr_path}'
        assert receipt.exists() and valid(io.read(receipt)),f'{name} receipt invalid'
        verify();publish(job_status='complete')
    wake=None
    try:
        if os.name=='nt':
            wake=ctypes.WinDLL('kernel32',use_last_error=True).SetThreadExecutionState
            wake.argtypes=[ctypes.c_uint32];wake.restype=ctypes.c_uint32
            io.atomic(STAGE/'power_guard.json',dict(active=bool(wake(0x80000001)),pid=os.getpid()))
        publish()
        job('preflight',['check_eatp_short_v24.py'],STAGE/'preflight_gate.json',lambda r:r.get('status')=='passed')
        publish(stage='pilot_training')
        for seed in (90,91,92):
            for cell in ('literal','pickup_prefix'):
                job(f'{cell}_{seed}',['eatp_short_v24.py','--cell',cell,'--seed',str(seed)],
                    STAGE/'training'/cell/f'seed_{seed}/progress.json',
                    lambda r:r.get('status')=='complete' and r.get('committed_episode')==300)
        publish(stage='screening')
        job('screen',['report_eatp_short_v24.py','screen'],STAGE/'selection.json',lambda r:r.get('status')=='complete')
        if io.read(STAGE/'selection.json')['screen_passed']:
            publish(stage='independent_confirmation')
            for cell in ('literal','pickup_prefix'):
                for seed in (90,91,92):
                    job(f'confirm_{cell}_{seed}',['report_eatp_short_v24.py','confirm','--cell',cell,'--seed',str(seed)],
                        STAGE/'confirmation'/cell/f'seed_{seed}/results.json',lambda r:r.get('status')=='complete' and r.get('labelled_rows')==60)
        publish(stage='report')
        job('report',['report_eatp_short_v24.py','report'],STAGE/'results.json',lambda r:r.get('status')=='complete')
        publish(status='complete',stage='complete',pilot_training_episodes=1800,formal_training_started=False,finished=time.time())
    except BaseException as error:publish(status='failed',error=str(error),finished=time.time());raise
    finally:
        if wake:wake(0x80000000);io.atomic(STAGE/'power_guard.json',dict(active=False,released=True,pid=os.getpid()))
        io.atomic(owner,dict(pid=os.getpid(),status=state['status'],finished=time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['setup','run','serve']);a=p.parse_args()
    {'setup':setup,'run':run,'serve':serve}[a.mode]()
