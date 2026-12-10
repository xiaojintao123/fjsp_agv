"""Read-only status page for v27; independent of frozen audit implementation."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import json
import os
import time

STAGE=Path(__file__).resolve().parent/'experiments/policy_credit_audit_20261116'


def read(p):
    try:return json.loads(p.read_text(encoding='utf8'))
    except (OSError,ValueError):return {}


def data():
    progress=[]
    for method in ('main','Lei'):
        for seed in (90,91,92):
            p=read(STAGE/'confirmation'/method/f'seed_{seed}/progress.json')
            progress.append(dict(method=method,seed=seed,completed=p.get('completed',0),status=p.get('status','queued')))
    cache=[read(p) for p in (STAGE/'cache').glob('**/results.json')]
    return dict(state=read(STAGE/'pipeline_status.json'),cache_completed=len(cache),
        cache_roles=sum(len(r.get('rows',[])) for r in cache),confirmations=progress,
        completed_schedules=sum(r['completed'] for r in progress),result=read(STAGE/'results.json'),time=time.time())


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>v27 机器更新与联合信用诊断</title><style>
body{background:#f4f6fb;color:#26324a;font:16px system-ui,sans-serif;max-width:1080px;margin:40px auto;padding:0 24px}h1{font-size:27px}article{background:white;border:1px solid #d4dceb;border-radius:14px;padding:24px;margin:18px 0}progress{width:100%;height:20px;accent-color:#5865df}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:12px;border-bottom:1px solid #e1e6f0}.note{color:#52617b;line-height:1.8}pre{white-space:pre-wrap}a{color:#4056cd}</style>
<h1>机器策略更新与联合信用诊断 · v27</h1><p class="note">冻结模型评估与缓存梯度审计；新增训练 0 回合，优化器更新 0 步。论文公开参数与原模型、选模、正式测试不变。</p>
<article><strong id="state">正在读取…</strong><p id="job"></p><p id="cache"></p><p id="count"></p><progress id="bar" max="576" value="0"></progress></article>
<article><h2>六故障工况 × 两个额外验证实例 × 三 seed</h2><table><thead><tr><th>方法</th><th>训练 seed</th><th>冻结排程</th><th>状态</th></tr></thead><tbody id="rows"></tbody></table></article>
<article><p class="note">共576次角色组合排程；其中144次原生端点须复现已有验证记录。实例83001/83002属于既有验证集，诊断不替代v25独立测试。梯度方向来自待更新缓存的只读计算，不等同历史真实小批量更新。</p><pre id="error"></pre><p id="updated"></p></article>
<script>async function update(){try{let d=await(await fetch('/data',{cache:'no-store'})).json();document.querySelector('#state').textContent=({running:'诊断运行中',complete:'诊断已完成',failed:'诊断停止，待核查'})[d.state.status]||'准备中';document.querySelector('#job').textContent='当前任务：'+(d.state.job||'准备协议');document.querySelector('#cache').textContent='缓存审计：'+d.cache_completed+'/9 组，角色计算 '+d.cache_roles+'/42';document.querySelector('#count').textContent='冻结排程：'+d.completed_schedules+'/576';document.querySelector('#bar').value=d.completed_schedules;document.querySelector('#rows').innerHTML=d.confirmations.map(r=>`<tr><td>${r.method}</td><td>${r.seed}</td><td>${r.completed}/96</td><td>${({complete:'完成',running:'运行中',queued:'待运行'})[r.status]||r.status}</td></tr>`).join('');document.querySelector('#error').textContent=d.state.error||'';document.querySelector('#updated').textContent='刷新于 '+new Date(d.time*1000).toLocaleString()}catch(e){document.querySelector('#error').textContent=e.message}}update();setInterval(update,5000)</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        if self.path=='/data':payload=json.dumps(data(),ensure_ascii=False).encode();kind='application/json'
        elif self.path=='/':payload=HTML.encode();kind='text/html'
        else:self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',kind+'; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(payload)));self.end_headers()
        try:self.wfile.write(payload)
        except (BrokenPipeError,ConnectionResetError):pass


if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    (STAGE/'live_server.json').write_text(json.dumps(dict(pid=os.getpid(),url=f'http://127.0.0.1:{server.server_port}/')),encoding='utf8')
    server.serve_forever()
