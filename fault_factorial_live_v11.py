"""Read-only, failure-aware monitor for the fault contribution study."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import json
import os
import time

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/fault_factorial_20261103'
OLD=ROOT/'experiments/reference_optimization_20261103'


def read(path, default=None):
    try:return json.loads(path.read_text(encoding='utf8'))
    except (OSError,ValueError):return default


def lines(path):
    try:
        out=[]
        for text in path.read_text(encoding='utf8').splitlines():
            try:out.append(json.loads(text))
            except ValueError:pass
        return out
    except OSError:return []


def data():
    queues={stage:read(STAGE/f'queue_{stage}.json',{})
            for stage in ('unit','mechanism','preflight','screening','replication','confirmation')}
    models=[]
    for cell in ('control','cap_only','tie_only','both'):
        for seed in (81,82):
            reused=cell in ('control','both')
            profile='reference_relu' if cell=='control' else 'reference_explore'
            folder=(OLD/'pilot'/profile/'breakdown'/f'seed_{seed}' if reused
                    else STAGE/'training'/cell/'breakdown'/f'seed_{seed}')
            progress=read(folder/'progress.json',{}); history=lines(folder/'history.jsonl')
            ep=max(progress.get('episode',0),len(history))
            jobs=[j for j in queues['screening'].get('jobs',[]) if j['label']==f'{cell}_{seed}']
            status=('已复用' if reused else '完成' if ep>=128 else '等待')
            if jobs and jobs[0]['status']=='running':status='固定验证中' if len(history)>progress.get('episode',0) else '训练中'
            if jobs and jobs[0]['status']=='failed':status='报错停止'
            models.append(dict(cell=cell,seed=seed,reused=reused,episode=ep,
                best=progress.get('best_validation_ttc'),updates=progress.get('updates',0),status=status,
                validation=[dict(episode=r['episode'],mean_ttc=r['mean_ttc']) for r in lines(folder/'validation.jsonl')]))
    mechanism=0
    for folder in (STAGE/'mechanism').glob('*') if (STAGE/'mechanism').exists() else []:
        mechanism+=read(folder/'progress.json',{}).get('completed',0)
    preflight=0
    for suffix in ('continuous/cap_only','continuous/tie_only','resumed/cap_only'):
        preflight+=len(lines(STAGE/'preflight'/suffix/'breakdown/seed_88020/history.jsonl'))
    return dict(time=time.time(),pipeline=read(STAGE/'pipeline_status.json',{}),queues=queues,models=models,
        mechanism_completed=mechanism,preflight_episodes=preflight,
        selection=read(STAGE/'selection.json',{}),gate=read(STAGE/'optimization_gate.json',{}))


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>故障场景贡献拆分</title>
<style>body{font:15px system-ui,"Microsoft YaHei",sans-serif;background:#f3f5f8;color:#172133;max-width:1160px;margin:28px auto;padding:0 20px}h1{font-size:26px}.muted{color:#64748b;line-height:1.7}.note{background:#e7eefc;padding:14px 18px;border-radius:10px}.stats{display:flex;gap:14px;flex-wrap:wrap}.stat,.panel{background:white;padding:18px;border-radius:10px;margin:14px 0}.stat{min-width:155px}.stat b{display:block;font-size:25px;margin-top:6px}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:10px 8px;border-bottom:1px solid #edf0f3}th{font-size:13px;color:#64748b}progress{width:100px}.bad{color:#b42318}canvas{width:100%;height:270px}.legend{display:flex;gap:15px;flex-wrap:wrap;font-size:13px}#queues{line-height:2}a{color:#2563eb}</style>
<h1>故障场景：探索约束与并列处理的贡献</h1><div class="muted">v11 · 2×2因子设计 · 训练种子81/82 · 6工况 × 5验证实例 · 每5秒更新</div>
<p class="note">正式2000回合重训尚未启动。先做240次固定网络对照，再只补齐缺少的4个128回合模型。共同初始化与优势归一化设置固定，车间、奖励、基线保持一致。</p>
<div class="stats"><div class="stat">当前阶段<b id="phase" style="font-size:20px">准备</b></div><div class="stat">固定网络评估<b id="mechanism">0 / 240</b></div><div class="stat">正确性预检训练<b id="preflight">0 / 24</b></div><div class="stat">新增筛选训练<b id="episodes">0 / 512</b></div></div>
<p id="error" class="bad"></p><div class="panel"><b>固定验证 TTC（越低越好）</b><p class="muted">实线seed81，虚线seed82。只显示64、128回合验证点；复用模型不计入新增512回合。</p><div class="legend" id="legend"></div><canvas id="chart" width="1080" height="270"></canvas></div>
<div class="panel"><table><thead><tr><th>因子组合</th><th>训练seed</th><th>回合</th><th>MUC更新</th><th>最佳验证TTC</th><th>状态</th></tr></thead><tbody id="rows"></tbody></table></div>
<div class="panel"><b>阶段队列</b><div id="queues"></div></div><p id="selection" class="muted"></p>
<script>const labels={control:'两者都关（共同设置）',cap_only:'只加探索约束',tie_only:'只改并列处理',both:'两者同时使用'},colors={control:'#758198',cap_only:'#2563eb',tie_only:'#07946b',both:'#d57718'},phases={unit:'契约检查',mechanism:'固定网络对照',preflight:'更新与恢复预检',screening:'补齐缺失训练格',replication:'额外训练种子确认',confirmation:'新实例确认验证',complete:'本轮完成'};const num=x=>x==null?'—':Number(x).toLocaleString('zh-CN',{maximumFractionDigits:2});document.getElementById('legend').innerHTML=Object.keys(labels).map(k=>`<span style="color:${colors[k]}">● ${labels[k]}</span>`).join('');
function draw(models){const c=document.getElementById('chart'),ctx=c.getContext('2d'),w=c.width,h=c.height;ctx.clearRect(0,0,w,h);let points=models.flatMap(m=>m.validation.map(v=>v.mean_ttc));ctx.font='12px sans-serif';ctx.fillStyle='#64748b';if(!points.length)return;let lo=Math.min(...points)*.92,hi=Math.max(...points)*1.06;if(hi<=lo)hi=lo+1;const X=e=>74+e/128*(w-105),Y=v=>h-36-(v-lo)/(hi-lo)*(h-65);for(let i=0;i<5;i++){const val=lo+(hi-lo)*i/4,y=Y(val);ctx.strokeStyle='#e2e8f0';ctx.setLineDash([]);ctx.beginPath();ctx.moveTo(74,y);ctx.lineTo(w-25,y);ctx.stroke();ctx.fillText(num(val),3,y+4)}[0,64,128].forEach(v=>ctx.fillText(v,X(v)-10,h-10));for(const m of models){ctx.strokeStyle=colors[m.cell];ctx.fillStyle=colors[m.cell];ctx.lineWidth=2;ctx.setLineDash(m.seed===82?[7,4]:[]);ctx.beginPath();m.validation.forEach((v,i)=>i?ctx.lineTo(X(v.episode),Y(v.mean_ttc)):ctx.moveTo(X(v.episode),Y(v.mean_ttc)));ctx.stroke();m.validation.forEach(v=>{ctx.beginPath();ctx.arc(X(v.episode),Y(v.mean_ttc),4,0,7);ctx.fill()})}ctx.setLineDash([])}
async function update(){try{const d=await(await fetch('/data',{cache:'no-store'})).json(),p=d.pipeline;document.getElementById('phase').textContent=p.status==='failed'?'报错停止':phases[p.phase]||'准备';document.getElementById('error').textContent=p.status==='failed'?p.error:'';document.getElementById('mechanism').textContent=d.mechanism_completed+' / 240';document.getElementById('preflight').textContent=d.preflight_episodes+' / 24';document.getElementById('episodes').textContent=d.models.filter(m=>!m.reused).reduce((a,m)=>a+m.episode,0)+' / 512';document.getElementById('rows').innerHTML=d.models.map(m=>`<tr><td style="color:${colors[m.cell]}">${labels[m.cell]}</td><td>${m.seed}</td><td><progress max="128" value="${m.episode}"></progress> ${m.episode}/128</td><td>${m.updates}</td><td>${num(m.best)}</td><td class="${m.status==='报错停止'?'bad':''}">${m.status}</td></tr>`).join('');draw(d.models);document.getElementById('queues').innerHTML=Object.entries(d.queues).filter(([k,v])=>v.jobs).map(([k,v])=>`${phases[k]}：${v.jobs.filter(j=>j.status==='complete').length}/${v.jobs.length} 完成 ${v.status==='failed'?'｜报错停止':v.status==='running'?'｜执行中':''}`).join('<br>');const s=d.selection,g=d.gate;document.getElementById('selection').textContent=g.status?(g.fault_improvement_confirmed?'本轮故障改善通过确认；正式全量重训前仍需其他场景回归。':'本轮筛选或确认未通过，未启动正式重训。'):s.status?(s.screen_passed?'候选已锁定：'+labels[s.selected_cell]+'；正在额外种子及新实例确认。':'没有候选达到预设门槛，正在生成报告。'):'筛选门槛：故障TTC相对原算法同预算基准降低至少5%，任一配对训练seed不恶化超过5%；选定后再用seed83与新实例确认。'}catch(e){document.getElementById('error').textContent='状态读取失败，稍后重试：'+e.message}}update();setInterval(update,5000);</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        route=self.path.split('?')[0]
        if route=='/data':payload=json.dumps(data(),ensure_ascii=False).encode('utf8');kind='application/json; charset=utf-8'
        elif route=='/':payload=HTML.encode('utf8');kind='text/html; charset=utf-8'
        else:self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
    def log_message(self,*args):pass


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=38569);args=parser.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    STAGE.mkdir(parents=True,exist_ok=True)
    (STAGE/'live_server.json').write_text(json.dumps(dict(pid=os.getpid(),url=f'http://127.0.0.1:{server.server_port}/',read_only=True)),encoding='utf8')
    server.serve_forever()
