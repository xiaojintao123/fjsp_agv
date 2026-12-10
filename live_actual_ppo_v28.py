"""Local read-only monitor of historical PPO replay; not a training controller."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
import time

STAGE=Path(__file__).resolve().parent/'experiments/actual_ppo_replay_20261117'


def read(p):
    try:return json.loads(p.read_text(encoding='utf8'))
    except (OSError,ValueError):return {}


def data():
    p=read(STAGE/'plan.json');rows=[];replayed=validated=actor_steps=0
    for spec in p.get('windows',[]):
        folder=STAGE/'replays'/spec['cell']/f'seed_{spec["seed"]}'/spec['phase']
        q=read(folder/'progress.json');result=read(folder/'results.json')
        count=(10 if result.get('numeric_replay_bitwise_equal') or q.get('stage')=='validation' else q.get('replayed',0))
        v=(30 if result.get('numeric_replay_bitwise_equal') else q.get('validation_completed',0))
        replayed+=count;validated+=v
        if result:steps=result.get('copied_actor_optimizer_steps',0)
        else:
            try:
                with (folder/'minibatches.jsonl').open(encoding='utf8') as stream:steps=sum(1 for line in stream if line.strip())
            except OSError:steps=0
        actor_steps+=steps
        rows.append(dict(cell=spec['cell'],seed=spec['seed'],phase=spec['phase'],progress=q,replayed=count,validated=v,
            copied_actor_steps=steps,numeric_replay_verified=result.get('numeric_replay_bitwise_equal',False)))
    preflight=read(STAGE/'preflight/literal/seed_88110/preflight/results.json')
    return dict(state=read(STAGE/'pipeline_status.json'),rows=rows,replayed_episodes=replayed,validation_replays=validated,
        copied_actor_steps=actor_steps,preflight_passed=preflight.get('numeric_replay_bitwise_equal',False),time=time.time())


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>v28 真实PPO更新重放</title><style>
body{max-width:1180px;margin:36px auto;padding:0 24px;background:#f3f6fc;color:#24324b;font:16px system-ui,sans-serif}h1{font-size:28px}article{padding:22px;background:white;border:1px solid #d5deed;border-radius:14px;margin:18px 0}.note{line-height:1.8;color:#53637f}progress{width:100%;height:20px;accent-color:#5865df}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:10px;border-bottom:1px solid #e0e7f2}pre{white-space:pre-wrap;color:#b6323b}</style>
<h1>真实PPO更新重放 · v28</h1><p class="note">副本重放已发生的训练与验证；新增训练预算0，原模型优化器更新0。副本会执行原有更新，其数量单独列出；保持论文公开参数。</p>
<article><strong id="state">读取中</strong><p id="job"></p><p id="preflight"></p><p id="count"></p><progress id="bar" max="120"></progress><p id="validation"></p><p id="steps"></p></article>
<article><table><thead><tr><th>语义</th><th>seed</th><th>时期</th><th>历史回合</th><th>验证重放</th><th>副本actor步数</th><th>终点核验</th></tr></thead><tbody id="rows"></tbody></table></article>
<article><p class="note">两种语义×三个seed×早期291–300/末期1991–2000，共12窗口。只有重放终点与原数值状态逐位一致，日志才用于解释。120个历史回合和360次已有验证重放不计为新训练或新独立测试。窗口范围不代表全部历史更新。</p><pre id="error"></pre><p id="time"></p></article>
<script>async function update(){try{let d=await(await fetch('/data',{cache:'no-store'})).json();document.querySelector('#state').textContent=({running:'历史更新重放中',complete:'全部重放完成',failed:'重放停止，待核查'})[d.state.status]||'准备中';document.querySelector('#job').textContent='当前任务：'+(d.state.job||'准备');document.querySelector('#preflight').textContent='观察器预检：'+(d.preflight_passed?'逐位一致，通过':'待完成');document.querySelector('#count').textContent='历史训练回合重放 '+d.replayed_episodes+'/120（新增预算0）';document.querySelector('#bar').value=d.replayed_episodes;document.querySelector('#validation').textContent='原验证排程重放 '+d.validation_replays+'/360';document.querySelector('#steps').textContent='副本实际actor优化器步数 '+d.copied_actor_steps;document.querySelector('#rows').innerHTML=d.rows.map(r=>`<tr><td>${r.cell==='literal'?'原定义':'取料前缀'}</td><td>${r.seed}</td><td>${r.phase==='early'?'早期':'末期'}</td><td>${r.replayed}/10</td><td>${r.validated}/30</td><td>${r.copied_actor_steps}</td><td>${r.numeric_replay_verified?'逐位一致':r.progress.status==='failed'?'失败':r.progress.stage==='validation'?'验证中':r.progress.status==='running'?'重放中':'待运行'}</td></tr>`).join('');document.querySelector('#error').textContent=d.state.error||'';document.querySelector('#time').textContent='最近刷新 '+new Date(d.time*1000).toLocaleString()}catch(e){document.querySelector('#error').textContent=e.message}}update();setInterval(update,5000)</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        if self.path=='/':body=HTML.encode();kind='text/html'
        elif self.path=='/data':body=json.dumps(data(),ensure_ascii=False).encode();kind='application/json'
        else:self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',kind+'; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers()
        try:self.wfile.write(body)
        except (ConnectionResetError,BrokenPipeError):pass


if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    (STAGE/'live_server.json').write_text(json.dumps(dict(pid=os.getpid(),url=f'http://127.0.0.1:{server.server_port}/')),encoding='utf8')
    server.serve_forever()
