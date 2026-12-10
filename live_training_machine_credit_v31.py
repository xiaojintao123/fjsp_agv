"""Local read-only viewer for actual-training machine-credit diagnosis."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import json
import os
import time

STAGE=Path(__file__).resolve().parent/'experiments/training_machine_credit_20261117'


def read(path):
    try:return json.loads(Path(path).read_text(encoding='utf8'))
    except (FileNotFoundError,json.JSONDecodeError,PermissionError):return {}


def data():
    return dict(state=read(STAGE/'pipeline_status.json'),lock=read(STAGE/'state_lock.json').get('continuations'),
        seeds=[dict(seed=s,capture=read(STAGE/'capture'/f'seed_{s}/progress.json'),control=read(STAGE/'control'/f'seed_{s}/progress.json'),
                    full=read(STAGE/'full'/f'seed_{s}/progress.json')) for s in (90,91,92)],
        gate=read(STAGE/'original_gate.json'),result=read(STAGE/'results.json').get('summary'),time=time.time())


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>v31 真实训练机器信用</title>
<style>body{max-width:1100px;margin:36px auto;padding:0 24px;font:16px system-ui;background:#f3f6fc;color:#24324b}article{background:white;border:1px solid #d5deed;border-radius:14px;margin:18px 0;padding:24px}p{line-height:1.8}table{width:100%;border-collapse:collapse}td,th{padding:12px;text-align:left;border-bottom:1px solid #e0e7f2}progress{width:100%;height:22px;accent-color:#5965df}pre{white-space:pre-wrap}</style>
<h1>真实训练机器探索与长期信用 · v31</h1><p>从三个seed真实末期训练片段抽12个状态，把实际优势、动作概率变化与配对长期收益对应起来。每动作4条后续策略随机流。</p>
<article><strong id="status">准备中</strong><p id="job"></p><p id="gate"></p><p id="progress"></p><progress id="bar" max="144"></progress></article>
<article><table><thead><tr><th>训练seed</th><th>历史片段重建</th><th>原随机后缀复现</th><th>配对续跑</th></tr></thead><tbody id="rows"></tbody></table></article>
<article><p>当前任务与AGV固定；后续三个角色按原sigma1随机策略执行，归一化按原训练流程更新。先通过12条原后缀完整复现，再开替代分支。外生故障在共有时段核对一致。</p><p>新增训练0回合，优化器更新0步。有限状态、每动作4条随机流仅用于诊断，不能当作总体胜率或超过Lei的成绩。正式模型和全部旧结果保留。</p><pre id="result"></pre><pre id="error"></pre><p id="time"></p></article>
<script>async function update(){try{let d=await(await fetch('/data',{cache:'no-store'})).json(),n=d.seeds.reduce((a,s)=>a+(s.full.completed||0),0);document.querySelector('#status').textContent=({running:'诊断运行中',complete:'诊断已完成',failed:'诊断停止，待核查'})[d.state.status]||'准备中';document.querySelector('#job').textContent='当前任务：'+(d.state.job||'登记方案');document.querySelector('#gate').textContent=d.gate.status==='passed'?'12条原随机后缀及归一化/RNG复现通过':'先完成原后缀复现';document.querySelector('#progress').textContent='配对续跑 '+n+'/'+(d.lock||144);document.querySelector('#bar').max=d.lock||144;document.querySelector('#bar').value=n;document.querySelector('#rows').innerHTML=d.seeds.map(s=>`<tr><td>${s.seed}</td><td>${s.capture.completed||0}/${s.capture.total||'待重建'}</td><td>${s.control.completed||0}/4</td><td>${s.full.completed||0}/${s.full.total||'待锁定'}</td></tr>`).join('');document.querySelector('#error').textContent=d.state.error||'';document.querySelector('#result').textContent=d.result?JSON.stringify(d.result,null,2):'';document.querySelector('#time').textContent='刷新于 '+new Date(d.time*1000).toLocaleString()}catch(e){document.querySelector('#error').textContent=e.message}}update();setInterval(update,5000)</script></html>'''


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
    STAGE.mkdir(parents=True,exist_ok=True);server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    (STAGE/'live_server.json').write_text(json.dumps(dict(pid=os.getpid(),url=f'http://127.0.0.1:{server.server_port}/')),encoding='utf8')
    server.serve_forever()
