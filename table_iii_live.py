"""Read-only progress of ten Table III models and 1000 evaluation schedules."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import argparse,json,os
from training_dashboard import process_alive
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/table_iii_v8_20261031'
def read(p):
    try:return json.loads(p.read_text(encoding='utf8'))
    except (OSError,ValueError):return {}
PAGE='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Table III 解码消融</title><style>body{font:16px/1.6 system-ui;background:#f4f6fa;color:#172334;max-width:1080px;margin:35px auto;padding:20px}.card{background:white;border:1px solid #dce3ed;border-radius:12px;padding:22px;margin:16px 0}table{width:100%;text-align:left;border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #eee}small{color:#5b697b}progress{width:140px}h1{font-size:26px}svg{width:100%;height:290px}</style><h1>Table III · 四项解码消融</h1><small>10模型 × 20固定实例 × 5种条件 · α=10 · 每模型2000回合 · seed50复用已完成模型</small><div class="card"><b id="state">读取中</b><p id="total"></p><table><thead><tr><th>种子</th><th>训练回合</th><th>参数更新</th><th>最佳验证回合</th><th>测试排程</th><th>阶段</th></tr></thead><tbody id="rows"></tbody></table></div><div class="card"><label>训练曲线 <select id="seed"></select></label><svg id="chart" viewBox="0 0 960 290"></svg><small>单回合TTC，越低越好；测试实例不参与模型选择。</small></div><small id="updated"></small><script>let current;let select=document.getElementById('seed');for(let s=51;s<60;s++)select.innerHTML+='<option>'+s+'</option>';select.onchange=()=>plot();function plot(){let d=current.models.find(x=>x.seed==select.value);let h=d.history||[];if(h.length<2){document.getElementById('chart').innerHTML='';return}let y=h.map(x=>x.ttc),lo=Math.min(...y),hi=Math.max(...y);let pts=h.map(x=>(40+880*x.episode/2000)+','+(250-220*(x.ttc-lo)/Math.max(hi-lo,1))).join(' ');document.getElementById('chart').innerHTML='<polyline fill="none" stroke="#377ab8" stroke-width="1.4" points="'+pts+'"/><text x="4" y="18">'+Math.round(hi)+'</text><text x="4" y="278">'+Math.round(lo)+'</text>'}async function refresh(){try{current=await(await fetch('/api/status',{cache:'no-store'})).json();let p=current.pipeline;document.getElementById('state').textContent=({preflight:'公式与真实排程预检中',running:'实验进行中',summarizing:'汇总结果中',complete:'全部完成',failed:'实验中断'}[p.status]||'准备中')+(p.error?'：'+p.error:'');document.getElementById('total').textContent='新训练 '+current.new_episodes+' / 18000 回合；已完成测试 '+current.schedules+' / 1000 排程';document.getElementById('rows').innerHTML=current.models.map(d=>'<tr><td>'+d.seed+(d.seed==50?'（复用）':'')+'</td><td>'+(d.progress.episode||0)+' / 2000</td><td>'+(d.progress.updates||0)+'</td><td>'+(d.progress.best_episode||'—')+'</td><td>'+d.schedules+' / 100</td><td>'+d.phase+'</td></tr>').join('');plot();document.getElementById('updated').textContent='每5秒刷新 · '+new Date().toLocaleTimeString()}catch(e){document.getElementById('state').textContent='暂时无法读取进度'}}refresh();setInterval(refresh,5000)</script></html>'''
PAGE=PAGE.replace("preflight:'公式与真实排程预检中'", "recovery_validation:'断点恢复一致性验证中',interrupted:'后台进程已中断',preflight:'公式与真实排程预检中'")
def snapshot():
    p=read(STAGE/'pipeline_status.json')
    live={w['seed']:process_alive(w['pid']) for w in p.get('workers',[])}
    if p.get('status') in ('running','preflight','summarizing','recovery_validation') and any(v is False for v in live.values()):
        p=dict(p,status='interrupted',error='后台进程已退出，页面保留的是最后记录。')
    workers={w['seed']:w['mode'] for w in p.get('workers',[])};rows=[]
    for s in range(50,60):
        folder=(ROOT/'experiments/paper_state_fix_20261030/results/nominal/seed_50' if s==50 else STAGE/f'results/nominal/seed_{s}')
        progress=read(folder/'progress.json');ev=read(STAGE/f'evaluation/progress_{s}.json');h=[]
        try:
            for line in (folder/'history.jsonl').read_text().splitlines():
                try:h.append(json.loads(line))
                except ValueError:pass
        except OSError:pass
        mode=workers.get(s);phase=('完成' if ev.get('status')=='complete' else ('训练中' if mode=='train' else ('测试中' if mode=='evaluate' else '排队中')))
        if live.get(s) is False and ev.get('status')!='complete':phase='已中断'
        rows.append(dict(seed=s,progress=progress,schedules=ev.get('completed',0),history=h,phase=phase))
    return dict(pipeline=p,models=rows,new_episodes=sum(r['progress'].get('episode',0) for r in rows if r['seed']!=50),schedules=sum(r['schedules'] for r in rows))
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        data=json.dumps(snapshot()).encode() if self.path.split('?')[0]=='/api/status' else PAGE.encode('utf8')
        self.send_response(200);self.send_header('Content-Type','application/json' if self.path.split('?')[0]=='/api/status' else 'text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):pass
    def log_message(self,*args):pass
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=0);args=parser.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    (STAGE/'live_server.json').write_text(json.dumps(dict(url=f'http://127.0.0.1:{server.server_port}/',pid=os.getpid())),encoding='utf8')
    server.serve_forever()
