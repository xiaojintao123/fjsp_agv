"""Read-only status for eight frozen-network arms and conditional short validation."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
import time

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/fault_norm_agv_20261104'


def read(path,default=None):
    try:return json.loads(path.read_text(encoding='utf8'))
    except (OSError,ValueError):return default


def data():
    plan=read(STAGE/'plan.json',{});queues={}
    for key in ('preflight','diagnosis','flow_preflight','flow_training','flow_replication','flow_confirmation'):
        queues[key]=read(STAGE/f'queue_{key}.json',{})
    arms=[]
    for name,config in plan.get('arms',{}).items():
        folder=STAGE/'evaluation'/name
        progress=read(folder/'progress.json',{})
        result=read(folder/'results.json',{})
        jobs=[j for j in queues['diagnosis'].get('jobs',[]) if j['label']==name]
        status=jobs[0]['status'] if jobs else 'queued'
        arms.append(dict(name=name,**config,completed=progress.get('completed',0),total=30,
            status=status,mean_ttc=result.get('mean_ttc')))
    models=[]
    flow=STAGE/'training_flow_screen'
    for phase,base,seeds,variants in (('flow_training',flow/'training',(81,82),('fix',)),
                                     ('flow_replication',flow/'replication',(83,),('control','fix'))):
        for seed in seeds:
            for variant in variants:
                p=read(base/variant/'breakdown'/f'seed_{seed}/progress.json',{})
                models.append(dict(phase=phase,variant=variant,seed=seed,episode=p.get('episode',0),
                    total=128,best=p.get('best_validation_ttc')))
    return dict(time=time.time(),pipeline=read(STAGE/'pipeline_status.json',{}),queues=queues,arms=arms,models=models,
        preflight=read(STAGE/'preflight_progress.json',{}),diagnosis=read(STAGE/'diagnosis.json',{}),
        flow_gate=read(flow/'optimization_gate.json',{}),flow_selection=read(flow/'selection.json',{}))


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>故障归一化与AGV对照</title>
<style>body{font:15px system-ui,"Microsoft YaHei",sans-serif;background:#f3f5f8;color:#172133;max-width:1160px;margin:28px auto;padding:0 20px}h1{font-size:26px}.muted{color:#64748b;line-height:1.7}.note{background:#e7eefc;padding:14px 18px;border-radius:10px}.stats{display:flex;gap:14px;flex-wrap:wrap}.stat,.panel{background:white;padding:18px;border-radius:10px;margin:14px 0}.stat{min-width:155px}.stat b{display:block;font-size:25px;margin-top:6px}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:10px 8px;border-bottom:1px solid #edf0f3}th{font-size:13px;color:#64748b}progress{width:100px}.bad{color:#b42318}#queues{line-height:2}</style>
<h1>故障归一化 × AGV：固定网络8组对照</h1><div class="muted">v12 · 最佳/后期任务统计 × 最佳/后期机器统计 × 原AGV/SCTA · 6工况 × 5验证实例</div>
<p class="note">三个网络固定为原主模型最佳检查点；AGV统计始终使用最佳快照。先做240次完整评估并分解等待。混合统计只用于诊断；有明确证据后，才短训验证“仅有效机器动作更新统计”的流程候选。正式2000回合重训尚未启动。</p>
<div class="stats"><div class="stat">当前阶段<b id="phase" style="font-size:20px">准备</b></div><div class="stat">原/仪表环境重放<b id="preflight">0 / 4</b></div><div class="stat">固定网络评估<b id="episodes">0 / 240</b></div><div class="stat">局部流程短训<b id="flow">尚未触发</b></div></div>
<p id="error" class="bad"></p><div class="panel"><table><thead><tr><th>任务统计</th><th>机器统计</th><th>AGV策略</th><th>完整排程</th><th>平均TTC</th><th>状态</th></tr></thead><tbody id="arms"></tbody></table><p class="muted">best=第100回合统计；late=第2000回合统计。TTC越低越好，每组30次评估完成后显示均值。统计器不在评估期间更新。</p></div>
<div class="panel"><b>阶段队列</b><div id="queues"></div></div><div class="panel"><b>条件触发的局部流程验证</b><p id="diagnosis" class="muted">先等待固定网络对照及统计人口核查。</p><table><thead><tr><th>阶段</th><th>方案</th><th>训练seed</th><th>回合</th><th>最佳验证TTC</th></tr></thead><tbody id="models"></tbody></table><p class="muted">首轮只新增两个128回合候选，复用v11仅并列处理作为控制；通过后才追加seed83及新实例确认。每个训练模型始终搭配自己的归一化统计。</p></div>
<script>const phases={preflight:'时间分解与重放预检',diagnosis:'固定网络8组对照',flow_preflight:'局部流程更新与恢复预检',flow_training:'有效动作统计短训',flow_replication:'额外训练种子确认',flow_confirmation:'新实例确认',complete:'本轮已完成'};const statuses={queued:'等待',running:'执行中',complete:'完成',failed:'报错停止'};const num=x=>x==null?'—':Number(x).toLocaleString('zh-CN',{maximumFractionDigits:2});
async function update(){try{const d=await(await fetch('/data',{cache:'no-store'})).json(),p=d.pipeline;document.getElementById('phase').textContent=p.status==='failed'?'报错停止':phases[p.phase]||'准备';document.getElementById('error').textContent=p.status==='failed'?p.error:'';document.getElementById('preflight').textContent=(d.preflight.completed||0)+' / 4';document.getElementById('episodes').textContent=d.arms.reduce((s,a)=>s+a.completed,0)+' / 240';document.getElementById('flow').textContent=d.queues.flow_training.jobs?d.models.filter(m=>m.phase==='flow_training').reduce((s,m)=>s+m.episode,0)+' / 256':'尚未触发';document.getElementById('arms').innerHTML=d.arms.map(a=>`<tr><td>${a.task_norm}</td><td>${a.machine_norm}</td><td>${a.agv==='learned'?'原学习策略':'SCTA'}</td><td><progress value="${a.completed}" max="30"></progress> ${a.completed}/30</td><td>${num(a.mean_ttc)}</td><td class="${a.status==='failed'?'bad':''}">${statuses[a.status]}</td></tr>`).join('');document.getElementById('queues').innerHTML=Object.entries(d.queues).filter(([k,v])=>v.jobs).map(([k,v])=>`${phases[k]}：${v.jobs.filter(j=>j.status==='complete').length}/${v.jobs.length} 完成 ｜ ${statuses[v.status]||v.status}`).join('<br>');document.getElementById('models').innerHTML=d.models.map(m=>`<tr><td>${m.phase==='flow_training'?'初筛':'额外种子'}</td><td>${m.variant==='fix'?'仅有效机器动作更新统计':'仅并列处理控制'}</td><td>${m.seed}</td><td>${m.episode}/128</td><td>${num(m.best)}</td></tr>`).join('');const x=d.diagnosis,g=d.flow_gate;document.getElementById('diagnosis').textContent=g.status?(g.improvement_confirmed?'局部流程通过新实例及额外种子确认；正式全量重训前仍需其他场景回归。':'局部流程筛选或确认未通过，正式重训未启动。'):x.status?(x.active_only_rms_screen_supported?'统计人口与同状态敏感性支持局部流程对照，按预先登记方案短训验证。':'证据条件未同时满足，没有自动补训；对照结果已保存待进一步解释。'):'先等待固定网络对照及统计人口核查。'}catch(e){document.getElementById('error').textContent='读取失败，稍后重试：'+e.message}}update();setInterval(update,5000);</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        route=self.path.split('?')[0]
        if route=='/data':body=json.dumps(data(),ensure_ascii=False).encode('utf8');kind='application/json; charset=utf-8'
        elif route=='/':body=HTML.encode('utf8');kind='text/html; charset=utf-8'
        else:self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    def log_message(self,*args):pass


if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    STAGE.mkdir(parents=True,exist_ok=True)
    (STAGE/'live_server.json').write_text(json.dumps(dict(pid=os.getpid(),url=f'http://127.0.0.1:{server.server_port}/',read_only=True)),encoding='utf8')
    server.serve_forever()
