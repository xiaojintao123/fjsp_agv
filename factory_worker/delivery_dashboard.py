from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import json
import threading

HTML='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>单厂房多智能体训练</title>
<style>body{font:16px system-ui;background:#f3f6fa;color:#1c2c42;margin:32px}h1{font-size:25px}.cards{display:flex;gap:16px;flex-wrap:wrap}.card{background:white;padding:18px 24px;border:1px solid #dce4ee;border-radius:10px;min-width:160px}.n{font-size:28px;font-weight:650;margin-top:8px}small{color:#637288}table{width:100%;border-collapse:collapse;background:white;margin-top:20px}th,td{padding:10px;text-align:left;border-bottom:1px solid #e1e7ef}th{background:#e8eff8}canvas{background:white;border:1px solid #dce4ee;margin-top:20px;border-radius:10px}#error{color:#b42318;white-space:pre-wrap}.note{max-width:1100px;line-height:1.7}</style>
<h1>基于多智能体强化学习的单厂房多资源约束协同调度方法研究</h1>
<p class="note">阶段1：任务—工人联合训练。优先保障订单交期，再缩短加急响应。任务、个人效率、缺勤与插单为已标明来源的仿真场景。资源可行与交期达标分别显示。</p>
<div class="cards"><div class="card">运行阶段<div class="n" id="phase">初始化</div></div><div class="card">训练seed<div class="n" id="seed">—</div></div><div class="card">已完成回合<div class="n" id="ep">0 / 90</div></div><div class="card">当前决策步<div class="n" id="step">0</div></div></div>
<p id="detail"></p><div id="error"></div><canvas id="plot" width="1100" height="260"></canvas>
<p><small>曲线为训练回报；选模按固定验证集的交期违反数、拖期和加急响应排序。不是只选择训练回报最高的模型。</small></p>
<table><thead><tr><th>seed</th><th>回合</th><th>准时率</th><th>延期订单数</th><th>加急响应总分钟</th><th>资源检查</th></tr></thead><tbody id="rows"></tbody></table>
<script>async function tick(){try{let [s,r]=await Promise.all([fetch('/status').then(x=>x.json()),fetch('/history').then(x=>x.json())]);phase.textContent=s.phase;seed.textContent=s.training_seed??'—';ep.textContent=(s.completed_episodes??0)+' / 90';step.textContent=s.current_decisions??0;detail.textContent=s.message??'';error.textContent=s.error??'';rows.innerHTML=r.slice(-16).reverse().map(x=>'<tr><td>'+x.training_seed+'</td><td>'+x.episode+'</td><td>'+(100*x.delivery.on_time_rate).toFixed(1)+'%</td><td>'+x.delivery.deadline_violation_count+'</td><td>'+x.delivery.expedite_response_minutes.toFixed(1)+'</td><td>'+(x.resource_valid?'通过':'失败')+'</td></tr>').join('');let c=plot.getContext('2d');c.clearRect(0,0,1100,260);c.fillStyle='#65758b';c.fillText('训练回报（按完成顺序）',20,24);let v=r.map(x=>x.return);if(v.length>1){let lo=Math.min(...v),hi=Math.max(...v),span=Math.max(.01,hi-lo);c.strokeStyle='#3864d9';c.beginPath();v.forEach((y,i)=>{let px=25+i*1050/Math.max(1,v.length-1),py=235-(y-lo)/span*190;i?c.lineTo(px,py):c.moveTo(px,py)});c.stroke();c.fillText(hi.toFixed(4),10,45);c.fillText(lo.toFixed(4),10,250)}}catch(e){detail.textContent='正在连接训练日志…'}}tick();setInterval(tick,2000)</script></html>'''


def serve(root,html=None):
    root=Path(root)
    page=HTML if html is None else html
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/':body=page.encode();typ='text/html; charset=utf-8'
            elif self.path=='/status':
                try:body=(root/'status.json').read_bytes()
                except FileNotFoundError:body=b'{"phase":"initializing"}'
                typ='application/json; charset=utf-8'
            elif self.path=='/history':
                p=root/'training.jsonl';rows=[]
                if p.exists():
                    for s in p.read_text(encoding='utf-8').splitlines():
                        try:rows.append(json.loads(s))
                        except json.JSONDecodeError:pass
                body=json.dumps(rows,ensure_ascii=False).encode();typ='application/json; charset=utf-8'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',typ);self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,name='delivery-dashboard',daemon=False)
    thread.start()
    return server,thread,f'http://127.0.0.1:{server.server_address[1]}/'
