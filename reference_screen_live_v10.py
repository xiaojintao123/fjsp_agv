"""Read-only local live monitor for the registered optimization screen."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json,os,time
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/reference_optimization_20261103'
def read(path,default=None):
    try:return json.loads(path.read_text(encoding='utf8'))
    except (OSError,ValueError):return default
def lines(path):
    try:
        rows=[]
        for line in path.read_text(encoding='utf8').splitlines():
            try:rows.append(json.loads(line))
            except ValueError:pass
        return rows
    except OSError:return []
def data():
    plan=read(STAGE/'screening_plan.json',{});models=[]
    for family in plan.get('families',[]):
        for profile in plan.get('profiles',{}):
            for seed in plan['training_seeds']:
                folder=STAGE/'pilot'/profile/family/f'seed_{seed}'
                p=read(folder/'progress.json',{})
                history=lines(folder/'history.jsonl');v=lines(folder/'validation.jsonl')
                models.append(dict(family=family,profile=profile,seed=seed,episode=p.get('episode',0),
                    total=128,updates=p.get('updates',0),best=p.get('best_validation_ttc'),
                    last_train_ttc=history[-1]['ttc'] if history else None,validation=v,
                    status='筛选完成' if p.get('episode',0)>=128 else '学习筛选中' if history else '等待'))
    return dict(time=time.time(),plan=plan,models=models,preflight=read(STAGE/'queue_preflight.json',{}),
        pilot=read(STAGE/'queue_pilot.json',{}),pipeline=read(STAGE/'pipeline_status.json',{}),
        selection=read(STAGE/'selection.json',{}),confirmation=read(STAGE/'queue_confirmation.json',{}))

HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>主方法优化筛选</title>
<style>body{font:15px system-ui,"Microsoft YaHei",sans-serif;background:#f3f5f8;color:#172133;max-width:1240px;margin:30px auto;padding:0 22px}h1{font-size:25px;margin-bottom:8px}.muted{color:#607086;line-height:1.7}.note{background:#e9effa;padding:13px 18px;border-radius:9px}.stats{display:flex;gap:15px;flex-wrap:wrap;margin:20px 0}.stat{background:white;padding:14px 22px;border-radius:10px;min-width:150px}.stat b{font-size:26px;display:block}.panel{background:white;padding:18px;border-radius:10px;margin:18px 0}table{width:100%;border-collapse:collapse}td,th{text-align:left;border-bottom:1px solid #edf0f3;padding:9px 7px}th{color:#53647a;font-size:13px}progress{width:110px}canvas{width:100%;height:250px}.legend{display:flex;gap:18px;font-size:13px;flex-wrap:wrap}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}#error{color:#b24c2d}</style>
<h1>主方法优化筛选</h1><div class="muted">新到达与故障 · 4个方案 · 训练种子81/82 · 每模型128回合 · 每5秒更新</div>
<p class="note">当前仅进行短程学习筛选，正式2000回合重训尚未启动。保留原仿真、奖励、单位高斯和5/1/5调整；不访问预留最终测试集。</p>
<div class="stats"><div class="stat"><span>筛选进度</span><b id="episodes">0 / 2048</b></div><div class="stat"><span>完成模型</span><b id="models">0 / 16</b></div><div class="stat"><span>当前阶段</span><b id="phase" style="font-size:20px">正确性预检</b></div></div>
<div class="legend" id="legend"></div><div class="panel"><b>固定验证集 TTC：新工件到达</b><p class="muted">越低越好。仅在64、128回合显示；实线为seed81，虚线为seed82。</p><canvas id="nominal" width="1120" height="250"></canvas></div>
<div class="panel"><b>固定验证集 TTC：机器故障</b><canvas id="breakdown" width="1120" height="250"></canvas></div>
<div class="panel"><table><thead><tr><th>场景</th><th>方案</th><th>训练种子</th><th>回合</th><th>更新</th><th>最近训练TTC*</th><th>最佳验证TTC</th><th>状态</th></tr></thead><tbody id="rows"></tbody></table><p class="muted">*训练工况会随MUC更新，最近训练TTC不能用于判断方案优劣。晋级按预先登记的固定验证指标。</p></div><p id="selection" class="muted"></p><p id="error"></p>
<script>const colors={baseline:'#758198',reference_relu:'#2563eb',reference_tanh:'#08916f',reference_explore:'#d57718'};const labels={baseline:'原基准',reference_relu:'参考ReLU',reference_tanh:'参考Tanh',reference_explore:'参考探索'};let number=x=>x==null?'—':Number(x).toLocaleString('zh-CN',{maximumFractionDigits:2});document.getElementById('legend').innerHTML=Object.keys(colors).map(k=>`<span><i class="dot" style="background:${colors[k]}"></i>${labels[k]}</span>`).join('');
function draw(id,all){const c=document.getElementById(id),x=c.getContext('2d'),w=c.width,h=c.height;x.clearRect(0,0,w,h);const m=all.filter(v=>v.family===id),points=m.flatMap(v=>v.validation.map(p=>p.mean_ttc));x.fillStyle='#718096';x.font='13px sans-serif';if(!points.length){x.fillText('等待固定验证点…',45,90);return}let lo=Math.min(...points)*.9,hi=Math.max(...points)*1.06;if(hi<=lo)hi=lo+1;const X=e=>65+e/128*(w-95),Y=v=>h-34-(v-lo)/(hi-lo)*(h-65);x.strokeStyle='#e1e7ef';x.lineWidth=1;x.setLineDash([]);for(let i=0;i<5;i++){let y=30+i*(h-64)/4;x.beginPath();x.moveTo(65,y);x.lineTo(w-25,y);x.stroke();x.fillText(number(hi-i*(hi-lo)/4),2,y+4)}[0,64,128].forEach(v=>x.fillText(v,X(v)-10,h-10));m.forEach(v=>{if(!v.validation.length)return;x.strokeStyle=colors[v.profile];x.fillStyle=colors[v.profile];x.lineWidth=2;x.setLineDash(v.seed===82?[7,4]:[]);x.beginPath();v.validation.forEach((p,i)=>i?x.lineTo(X(p.episode),Y(p.mean_ttc)):x.moveTo(X(p.episode),Y(p.mean_ttc)));x.stroke();v.validation.forEach(p=>{x.beginPath();x.arc(X(p.episode),Y(p.mean_ttc),4,0,7);x.fill()})});x.setLineDash([])}
async function update(){try{const d=await(await fetch('/data',{cache:'no-store'})).json();document.getElementById('error').textContent='';document.getElementById('episodes').textContent=d.models.reduce((a,v)=>a+v.episode,0)+' / 2048';document.getElementById('models').textContent=d.models.filter(v=>v.episode>=128).length+' / 16';document.getElementById('phase').textContent=d.pipeline.status==='screen_complete'?'筛选已完成':d.confirmation.status?'新确认验证':d.pilot.status?'短程学习筛选':'正确性预检';document.getElementById('rows').innerHTML=d.models.map(v=>`<tr><td>${v.family==='nominal'?'新到达':'故障'}</td><td style="color:${colors[v.profile]}">${labels[v.profile]}</td><td>${v.seed}</td><td><progress value="${v.episode}" max="128"></progress> ${v.episode}/128</td><td>${v.updates}</td><td>${number(v.last_train_ttc)}</td><td>${number(v.best)}</td><td>${v.status}</td></tr>`).join('');draw('nominal',d.models);draw('breakdown',d.models);document.getElementById('selection').textContent=d.selection.status?(d.selection.screen_passed?'已锁定候选：'+labels[d.selection.selected_profile]+'；仍需确认验证与其余场景检查。':'尚无方案通过预登记晋级门槛，未启动正式重训。'):'晋级要求：两个场景均比同预算基准改善至少5%，任一配对训练种子不恶化超过5%。'}catch(e){document.getElementById('error').textContent='状态读取失败，稍后自动重试：'+e.message}}update();setInterval(update,5000);</script></html>'''

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split('?')[0]=='/data':body=json.dumps(data(),ensure_ascii=False).encode('utf8');kind='application/json; charset=utf-8'
        elif self.path.split('?')[0]=='/':body=HTML.encode('utf8');kind='text/html; charset=utf-8'
        else:self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    def log_message(self,*args):pass

if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);url=f'http://127.0.0.1:{server.server_port}/'
    (STAGE/'live_server.json').write_text(json.dumps(dict(pid=os.getpid(),url=url,port=server.server_port,read_only=True),indent=2),encoding='utf8')
    print(url,flush=True);server.serve_forever()
