"""Small cached live projection; never reload full historical result payloads."""
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
import argparse
import json
import os
import threading
import time

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/fault_full_budget_20261105'
CACHE={};LOCK=threading.Lock()


def cached(path):
    try:
        stamp=(path.stat().st_mtime_ns,path.stat().st_size)
        with LOCK:
            if path not in CACHE or CACHE[path][0]!=stamp:CACHE[path]=(stamp,json.loads(path.read_text(encoding='utf8')))
            return CACHE[path][1]
    except (OSError,ValueError):return {}


def data():
    rows=[]
    for seed in (84,85,86):
        for arm in ('A','B'):
            folder=STAGE/'training'/arm/f'seed_{seed}'
            rows.append(dict(arm=arm,seed=seed,progress=cached(folder/'progress.json'),curve=cached(folder/'curve.json'),
                evaluation={label:cached(STAGE/'evaluation'/label/arm/f'seed_{seed}/progress.json') for label in ('selected','final')}))
    return dict(pipeline=cached(STAGE/'pipeline_status.json'),preflight=cached(STAGE/'preflight_gate.json'),
        power=cached(STAGE/'power_guard.json'),models=rows,time=time.time())


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>故障 A/B · 2000 回合 × 6 模型</title><style>
body{font:15px system-ui,"Microsoft Yahei",sans-serif;background:#f4f6fa;color:#18263e;margin:0}main{max-width:1220px;margin:auto;padding:28px}h1{font-size:25px;margin:0 0 9px}p{line-height:1.65;color:#56647b}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}.card,section{background:white;border:1px solid #dfe5ef;border-radius:12px;padding:18px;margin-bottom:16px}.big{font-size:25px;font-weight:700;margin:6px 0}progress{width:100%;height:20px;accent-color:#236bd8}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:12px 8px;text-align:left;border-bottom:1px solid #edf0f6}th{color:#63728a;font-size:13px}canvas{width:100%;height:330px}.muted{font-size:13px;color:#758097}.bad{color:#bc3131;white-space:pre-wrap}.legend span{display:inline-block;margin:5px 18px 5px 0}#current{overflow-wrap:anywhere}@media(max-width:800px){.grid{grid-template-columns:1fr}main{padding:14px}table{font-size:12px}td,th{padding:8px 3px}}</style>
<main><h1>故障场景 A/B 完整预算验证</h1><p>A：冻结并列处理版本 · B：仅增加有效机器动作更新 RMS。固定顺序 A84 → B84 → A85 → B85 → A86 → B86；每个模型 2000 回合，全部结果保留。</p>
<div class="grid"><div class="card">正式训练总进度<div id="count" class="big">0 / 12,000</div><progress id="bar" max="12000" value="0"></progress></div><div class="card">当前任务<div id="current" class="big">读取中</div><span id="phase" class="muted"></span></div><div class="card">检查与系统请求<div id="gate" class="big">预检待完成</div><span id="power" class="muted"></span></div></div>
<section><h2 style="font-size:18px;margin-top:0">固定验证曲线 · TTC 越低越好</h2><canvas id="chart"></canvas><div id="legend" class="legend muted"></div><p class="muted">每100回合验证：6工况 × 5固定实例。主选模区间预登记为1500–2000（本地定义）；同时报告第2000回合。全程验证最优点仅供曲线观察。</p></section>
<section><table><thead><tr><th>模型</th><th>训练回合</th><th>更新次数</th><th>全程验证最优</th><th>后期选模</th><th>状态 / 验证进度</th></tr></thead><tbody id="rows"></tbody></table><p class="muted">训练实例随更新变化，训练 TTC 不能直接用来比较 A/B。预检回合单独计数，不计入12,000回合。</p><p id="error" class="bad"></p></section>
<p id="updated" class="muted"></p></main><script>
const colors=['#236bd8','#de7c17','#168672','#ae4ead','#687b12','#c04b58'];
const fmt=v=>v==null?'—':Number(v).toLocaleString('zh-CN',{maximumFractionDigits:2});
const phase={training:'训练',validation:'固定验证',preflight:'技术预检',evaluation:'新实例评估',complete:'完成',failed:'失败',report:'汇总',starting:'准备'};
function chart(models){let c=document.getElementById('chart'),dpr=window.devicePixelRatio||1,w=c.clientWidth,h=330;c.width=w*dpr;c.height=h*dpr;let ctx=c.getContext('2d');ctx.scale(dpr,dpr);let all=models.flatMap(m=>(m.curve.validation||[])),max=Math.max(1,...all.map(x=>x.mean_ttc))*1.08;let l=65,r=18,t=20,b=38,pw=w-l-r,ph=h-t-b;ctx.fillStyle='#f3f7fd';ctx.fillRect(l+pw*.75,t,pw*.25,ph);ctx.strokeStyle='#dfe5ef';ctx.font='12px system-ui';ctx.fillStyle='#6c7b90';for(let i=0;i<=4;i++){let y=t+ph*i/4;ctx.beginPath();ctx.moveTo(l,y);ctx.lineTo(w-r,y);ctx.stroke();ctx.fillText(Math.round(max*(1-i/4)).toLocaleString(),3,y+4)}for(let ep=0;ep<=2000;ep+=500)ctx.fillText(String(ep),l+pw*ep/2000-12,h-10);models.forEach((m,i)=>{ctx.strokeStyle=colors[i];ctx.lineWidth=2;ctx.setLineDash(m.arm==='B'?[7,4]:[]);ctx.beginPath();(m.curve.validation||[]).forEach((v,j)=>{let x=l+pw*v.episode/2000,y=t+ph*(1-v.mean_ttc/max);j?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.stroke()});ctx.setLineDash([]);if(!all.length){ctx.fillStyle='#758097';ctx.fillText('第100回合验证完成后出现首个数据点',l+30,t+ph/2)}document.getElementById('legend').innerHTML=models.map((m,i)=>`<span style="color:${colors[i]}">● ${m.arm} / seed${m.seed}${m.arm==='B'?'（虚线）':''}</span>`).join('')}
async function refresh(){try{let d=await (await fetch('/data',{cache:'no-store'})).json(),p=d.pipeline,total=d.models.reduce((n,m)=>n+Math.min(2000,m.progress.episode||0),0);document.getElementById('count').textContent=fmt(total)+' / 12,000';document.getElementById('bar').value=total;document.getElementById('current').textContent=p.job||'队列待启动';document.getElementById('phase').textContent=(phase[p.stage]||p.stage||'准备')+' · '+(p.status||'等待');document.getElementById('gate').textContent=d.preflight.status==='passed'?'技术预检通过':p.stage==='preflight'?'正在技术预检':'预检待完成';document.getElementById('power').textContent=d.power.status==='active'?'临时防自动休眠请求已激活':d.power.status==='released'?'防休眠请求已释放':'防休眠状态：'+(d.power.status||'未启动');document.getElementById('rows').innerHTML=d.models.map(m=>{let q=m.progress;return `<tr><td>${m.arm} / seed${m.seed}</td><td>${q.episode||0} / 2000</td><td>${q.updates||0}</td><td>${fmt(q.best_validation_ttc)}${q.best_episode?' @'+q.best_episode:''}</td><td>${fmt(q.selected_validation_ttc)}${q.selected_episode?' @'+q.selected_episode:''}</td><td>${q.status==='complete'?'完成':q.status==='failed'?'失败':q.episode!=null?(phase[q.phase]||q.phase):'待运行'}${q.phase==='validation'?' '+q.validation_completed+'/'+q.validation_total:''}</td></tr>`}).join('');document.getElementById('error').textContent=p.status==='failed'?(p.error||'队列失败，请检查日志'):'';document.getElementById('updated').textContent='页面更新 '+new Date(d.time*1000).toLocaleString()+' · 队列心跳 '+(p.updated?new Date(p.updated*1000).toLocaleString():'—')+' · 新评估：6工况×20实例/模型/口径；全部选模后统一锁定。';chart(d.models)}catch(e){document.getElementById('error').textContent='状态读取失败：'+e.message}}
refresh();setInterval(refresh,5000);</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        if self.path.split('?')[0]=='/data':payload=json.dumps(data(),ensure_ascii=False).encode();kind='application/json'
        elif self.path.split('?')[0]=='/':payload=HTML.encode();kind='text/html'
        else:self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(payload)))
        self.end_headers();self.wfile.write(payload)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=0);a=p.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
    STAGE.mkdir(parents=True,exist_ok=True)
    (STAGE/'live_server.json').write_text(json.dumps(dict(pid=os.getpid(),port=server.server_port,
        url=f'http://127.0.0.1:{server.server_port}/',started=time.time())),encoding='utf8')
    server.serve_forever()
