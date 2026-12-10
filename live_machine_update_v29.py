"""Read-only monitor for the matched copied single-update sensitivity trial."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
import time

STAGE=Path(__file__).resolve().parent/'experiments/machine_update_factor_20261117'


def read(p):
    try:return json.loads(p.read_text(encoding='utf8'))
    except (OSError,ValueError):return {}


def data():
    captures=[];screen=[];confirmation=[]
    for seed in (90,91,92):
        c=read(STAGE/'captures'/f'seed_{seed}/capture.json')
        p=read(STAGE/'control_replay/replays/pickup_prefix'/f'seed_{seed}/late/progress.json')
        captures.append(dict(seed=seed,status=c.get('status','queued'),numeric_control_verified=c.get('original_control_window_numeric_endpoint_exact',False),
            progress=p,update_episode=c.get('episode'),extra_actor_steps=c.get('extra_candidate_actor_steps',0)))
        for phase,out in (('screen',screen),('confirmation',confirmation)):
            q=read(STAGE/'evaluation'/phase/f'seed_{seed}/progress.json')
            out.append(dict(seed=seed,completed=q.get('completed',0),status=q.get('status','queued')))
    return dict(state=read(STAGE/'pipeline_status.json'),captures=captures,screen=screen,confirmation=confirmation,
        gate=read(STAGE/'screen_gate.json'),result=read(STAGE/'results.json'),time=time.time())


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>v29 机器头单因素验证</title><style>
body{max-width:1120px;margin:36px auto;padding:0 24px;font:16px system-ui,sans-serif;background:#f3f6fc;color:#24324b}h1{font-size:28px}article{background:white;border:1px solid #d5deed;border-radius:14px;margin:18px 0;padding:22px}p{line-height:1.7}.note{color:#53637f}table{border-collapse:collapse;width:100%}td,th{text-align:left;border-bottom:1px solid #e0e7f2;padding:11px}progress{width:100%;height:20px;accent-color:#5965df}pre{white-space:pre-wrap;color:#ad3445}</style>
<h1>机器头单次更新 · 单因素验证 v29</h1><p class="note">仅副本机器actor梯度范数上限1→2；PPO概率比裁剪0.2、critic及其他actor、σ=1、MS=1、状态和奖励均保持原设置。这是本地敏感性实验，尚非作者确认修复。</p>
<article><strong id="state">读取中</strong><p id="job"></p><p id="capture"></p><p id="screen"></p><progress id="bar" max="108"></progress><p id="confirm"></p><p id="gate"></p></article>
<article><table><thead><tr><th>训练seed</th><th>原窗口终点核验</th><th>更新回合</th><th>额外副本actor步数</th><th>筛选排程</th><th>后续验证</th></tr></thead><tbody id="rows"></tbody></table></article>
<article><p class="note">三个seed、六种工况。control/candidate/no-machine-step参考各12排程，共108次筛选。门槛：平均TTC降低至少3%，每seed退化不超过2%，至少两seed改善；通过后才运行72次后续验证。未通过则保留负结果并停止本候选。</p><p class="note">新增采样训练回合0、原模型优化器更新0。副本执行历史重放和额外离线更新，计算量单独列出，不能称为零训练计算。固定验证实例不属于全新独立排名测试；正式模型和原成绩不替换。</p><pre id="error"></pre><p id="time"></p></article>
<script>async function update(){try{let d=await(await fetch('/data',{cache:'no-store'})).json();let n=d.screen.reduce((a,r)=>a+r.completed,0),c=d.confirmation.reduce((a,r)=>a+r.completed,0);document.querySelector('#state').textContent=({running:'单因素验证运行中',complete:'验证已完成',failed:'队列停止，待核查'})[d.state.status]||'控制窗口技术检查';document.querySelector('#job').textContent='当前任务：'+(d.state.job||'首个seed技术核验');document.querySelector('#capture').textContent='控制窗口逐位一致：'+d.captures.filter(r=>r.numeric_control_verified).length+'/3';document.querySelector('#screen').textContent='固定验证筛选 '+n+'/108';document.querySelector('#bar').value=n;document.querySelector('#confirm').textContent='条件后续验证 '+c+'/72';document.querySelector('#gate').textContent=Object.hasOwn(d.gate,'passed')?(d.gate.passed?'筛选门槛通过，进入后续验证':'筛选门槛未通过；本候选不追加训练'):'筛选结束后统一判定，不按中途结果删选';document.querySelector('#rows').innerHTML=d.captures.map((r,i)=>`<tr><td>${r.seed}</td><td>${r.numeric_control_verified?'逐位一致':r.progress.stage==='validation'?'原验证重放中':r.progress.status==='running'?'历史回合重放中':'待完成'}</td><td>${r.update_episode??'—'}</td><td>${r.extra_actor_steps}</td><td>${d.screen[i].completed}/36</td><td>${d.confirmation[i].completed}/24</td></tr>`).join('');document.querySelector('#error').textContent=d.state.error||'';document.querySelector('#time').textContent='刷新于 '+new Date(d.time*1000).toLocaleString()}catch(e){document.querySelector('#error').textContent=e.message}}update();setInterval(update,5000)</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        if self.path=='/':body=HTML.encode();kind='text/html'
        elif self.path=='/data':body=json.dumps(data(),ensure_ascii=False).encode();kind='application/json'
        else:self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',kind+'; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers()
        try:self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):pass


if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    (STAGE/'live_server.json').write_text(json.dumps(dict(pid=os.getpid(),url=f'http://127.0.0.1:{server.server_port}/')),encoding='utf8')
    server.serve_forever()
