"""Read-only localhost dashboard for the finite v32 training queue."""
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import json
import os
import time
import candidate_common_v32 as c

HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>v32 候选注意力训练</title>
<style>body{margin:0;background:#f3f5fb;color:#23314d;font:15px system-ui}main{max-width:1250px;margin:30px auto;padding:0 24px}h1{font-size:26px}small{color:#687991}.card{background:white;border:1px solid #dae1ef;border-radius:14px;padding:20px;margin:18px 0}table{border-collapse:collapse;width:100%}th,td{padding:12px;text-align:left;border-bottom:1px solid #edf0f7}th{color:#65748b}progress{width:150px;accent-color:#6854d8}canvas{width:100%;height:320px}#phase{color:#315cc5}.tag{color:#6845b7;background:#f1ecff;padding:6px 10px;border-radius:8px}</style>
<main><span class="tag">公开论文启发的方法改进 · 非原论文逐项复现</span><h1>规则引导候选注意力 MAPPO · v32</h1>
<p>4 种方法 × 3 个新训练 seed × 300 回合。保留原版与 Lei，每 100 回合固定验证，全部训练后再做独立测试。</p>
<section class="card"><b id="phase">正在读取…</b><p id="total"></p><small id="time"></small></section>
<section class="card"><h3>实时训练队列</h3><table><thead><tr><th>方法</th><th>seed</th><th>状态</th><th>回合</th><th>进度</th><th>PPO 更新</th><th>验证 TTC（选定）</th></tr></thead><tbody id="rows"></tbody></table></section>
<section class="card"><h3>固定验证集 TTC 曲线（越低越好）</h3><canvas id="chart"></canvas><p id="legend"></p><small>第 200、300 回合中选择验证 TTC 较低者，同时报告第 300 回合。短训曲线不能证明整体领先。</small></section>
<section class="card"><h3>预检与公平比较</h3><p id="check"></p><p>奖励、故障、工件生成与完成统计沿用冻结版本。改进版变更候选动作分布和注意力编码。Lei 沿用现有公开结构改造版，未披露部分保留原本地定义。</p><p id="summary"></p></section></main>
<script>const names={original:'原复现版',direct_pdr:'直接选择消融',attention:'候选注意力改进',Lei:'Lei 本地改造版'};const colors={original:'#526e9b',direct_pdr:'#e09e22',attention:'#7654da',Lei:'#16a18e'};
async function refresh(){try{let d=await(await fetch('/data')).json();document.getElementById('phase').textContent=d.queue.status+' · '+(d.queue.current||'准备中')+(d.queue.error?' · '+d.queue.error:'');let n=d.models.reduce((a,x)=>a+(x.progress.episode||0),0);document.getElementById('total').textContent=`正式短训 ${n}/3600 回合 · 完成 ${d.models.filter(x=>x.progress.status==='complete').length}/12 个模型`;document.getElementById('time').textContent='更新 '+new Date().toLocaleTimeString();document.getElementById('check').textContent=d.preflight?'预检通过：无效候选屏蔽、概率重建、梯度、物理完成与奖励校验、连续训练与断点续训一致。':'正在预检；通过后自动进入短训。';document.getElementById('rows').innerHTML=d.models.map(x=>{let p=x.progress;return `<tr><td style="color:${colors[x.arm]}">${names[x.arm]}</td><td>${x.seed}</td><td>${p.phase||p.status||'排队'}</td><td>${p.episode||0}/300</td><td><progress value="${p.episode||0}" max="300"></progress></td><td>${p.updates||0}</td><td>${p.refs?.selected?.mean_ttc?.toFixed(2)||'—'}</td></tr>`}).join('');draw(d.models);document.getElementById('legend').innerHTML=Object.keys(names).map(k=>`<span style="color:${colors[k]};margin-right:24px">● ${names[k]}</span>`).join('');document.getElementById('summary').textContent=d.summary?'评估已完成，详细结果见 summary.json 与输出报告。':'';}catch(e){document.getElementById('phase').textContent='等待数据 '+e.message}}
function draw(models){let c=document.getElementById('chart'),r=c.getBoundingClientRect(),ratio=devicePixelRatio||1;c.width=r.width*ratio;c.height=320*ratio;let g=c.getContext('2d');g.scale(ratio,ratio);let w=r.width,h=320,pts=models.flatMap(x=>x.curve);g.clearRect(0,0,w,h);if(!pts.length){g.fillStyle='#8190aa';g.fillText('首次验证完成后显示曲线',40,160);return}let lo=Math.min(...pts.map(x=>x.mean_ttc))*.95,hi=Math.max(...pts.map(x=>x.mean_ttc))*1.05;const X=x=>65+(w-95)*x/300,Y=y=>h-35-(h-65)*(y-lo)/(hi-lo||1);g.font='12px system-ui';for(let i=0;i<5;i++){let y=lo+(hi-lo)*i/4;g.strokeStyle='#edf0f7';g.beginPath();g.moveTo(65,Y(y));g.lineTo(w-25,Y(y));g.stroke();g.fillStyle='#7b8aa2';g.fillText(y.toFixed(0),5,Y(y)+4)}for(let x of [0,100,200,300])g.fillText(x,X(x),h-10);for(let m of models){g.strokeStyle=colors[m.arm];g.fillStyle=colors[m.arm];g.lineWidth=2;g.setLineDash(m.seed%3===0?[5,4]:m.seed%3===1?[]:[2,3]);g.beginPath();m.curve.forEach((p,i)=>i?g.lineTo(X(p.episode),Y(p.mean_ttc)):g.moveTo(X(p.episode),Y(p.mean_ttc)));g.stroke();g.setLineDash([]);for(let p of m.curve){g.beginPath();g.arc(X(p.episode),Y(p.mean_ttc),3,0,Math.PI*2);g.fill()}}}
refresh();setInterval(refresh,3000);window.addEventListener('resize',refresh);</script></html>'''


def data():
    plan=c.read(c.STAGE/'plan.json')
    models=[]
    for seed in plan['training_seeds']:
        for arm in plan['training_order_per_seed']:
            folder=c.folder(arm,seed)
            progress=c.read(folder/'progress.json') if (folder/'progress.json').exists() else dict(status='queued')
            curve=[]
            if (folder/'validation.jsonl').exists():
                for s in (folder/'validation.jsonl').read_text(encoding='utf-8').splitlines():
                    try:r=json.loads(s);curve.append(dict(episode=r['episode'],mean_ttc=r['mean_ttc']))
                    except json.JSONDecodeError:continue
            models.append(dict(arm=arm,seed=seed,progress=progress,curve=curve))
    return dict(queue=c.read(c.STAGE/'queue.json') if (c.STAGE/'queue.json').exists() else dict(status='queued'),
        models=models,preflight=(c.STAGE/'preflight_gate.json').exists(),
        summary=c.read(c.STAGE/'summary.json') if (c.STAGE/'summary.json').exists() else None)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            body=json.dumps(data(),ensure_ascii=False).encode() if self.path.startswith('/data') else HTML.encode()
            self.send_response(200)
            self.send_header('Content-Type','application/json; charset=utf-8' if self.path.startswith('/data') else 'text/html; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionAbortedError,ConnectionResetError,BrokenPipeError):pass
    def log_message(self,*a):pass


if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    url=f'http://127.0.0.1:{server.server_port}/'
    c.atomic(c.STAGE/'live.json',dict(url=url,pid=os.getpid(),started=time.time()))
    print(url,flush=True)
    server.serve_forever()
