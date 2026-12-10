"""Read-only local Fig.6 progress page."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json,os
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/fig6_reward_v8_20261031'
def read(p):
    try:return json.loads(p.read_text(encoding='utf8'))
    except (OSError,ValueError):return {}
PAGE='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Fig.6 奖励消融</title><style>body{font:16px/1.6 system-ui;background:#f4f6fa;color:#172334;margin:35px auto;max-width:1000px;padding:20px}.card{background:white;border:1px solid #dde3ed;border-radius:12px;padding:22px;margin:16px 0}progress{width:100%}svg{width:100%;height:300px}small{color:#5b697b}h1{font-size:26px}table{width:100%;text-align:left}td,th{padding:8px}</style><h1>Fig.6 奖励函数消融</h1><small>各2000回合 · 固定验证选模型 · 同一30实例配对评估</small><div class="card"><table><tr><th>奖励</th><th>训练</th></tr><tr><td>α=10：包含机器空闲惩罚</td><td>已完成，复用v8模型</td></tr><tr><td>α=0：仅EWT差分</td><td id="count">读取中</td></tr></table><progress id="bar" max="2000" value="0"></progress><p id="state"></p><small id="meta"></small></div><div class="card"><b>α=0 单回合训练TTC（越低越好）</b><svg id="chart" viewBox="0 0 900 300"></svg><small>训练实例随更新变化；正式判断以固定测试实例为准。</small></div><p id="updated"></p><script>async function refresh(){try{const d=await(await fetch('/api/status',{cache:'no-store'})).json();let h=d.history,p=d.progress,s=d.pipeline;document.getElementById('count').textContent=(p.episode||0)+' / 2000';document.getElementById('bar').value=p.episode||0;let names={preflight:'训练前验证中',training:'α=0 正在训练',evaluating:'两个模型正在共同测试30实例',complete:'实验完成',failed:'实验中断'};document.getElementById('state').textContent=(names[s.status]||'准备中')+(s.error?'：'+s.error:'');document.getElementById('meta').textContent='参数更新 '+(p.updates||0)+' 次；最佳验证回合 '+(p.best_episode||'尚未验证');if(h.length>1){let y=h.map(x=>x.ttc),lo=Math.min(...y),hi=Math.max(...y);let pts=h.map((x,i)=>(30+840*x.episode/2000)+','+(270-240*(x.ttc-lo)/Math.max(hi-lo,1))).join(' ');document.getElementById('chart').innerHTML='<polyline fill="none" stroke="#377ab8" stroke-width="1.5" points="'+pts+'"/><text x="5" y="20">'+Math.round(hi)+'</text><text x="5" y="290">'+Math.round(lo)+'</text>'}document.getElementById('updated').textContent='每5秒刷新 · '+new Date().toLocaleTimeString()}catch(e){document.getElementById('state').textContent='暂时无法读取进度'} }refresh();setInterval(refresh,5000)</script></html>'''
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split('?')[0]=='/api/status':
            folder=STAGE/'results/nominal/seed_50';history=[]
            try:
                for line in (folder/'history.jsonl').read_text().splitlines():
                    try:history.append(json.loads(line))
                    except ValueError:pass
            except OSError:pass
            data=json.dumps(dict(pipeline=read(STAGE/'pipeline_status.json'),progress=read(folder/'progress.json'),history=history)).encode();kind='application/json'
        else:data=PAGE.encode('utf8');kind='text/html; charset=utf-8'
        self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):pass
    def log_message(self,*args):pass
if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    (STAGE/'live_server.json').write_text(json.dumps(dict(url=f'http://127.0.0.1:{server.server_port}/',pid=os.getpid())),encoding='utf8')
    server.serve_forever()
