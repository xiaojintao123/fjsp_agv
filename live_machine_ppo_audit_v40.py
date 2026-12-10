"""Read-only progress for exact historical PPO audit."""
import json
import os
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import machine_ppo_audit_v40 as c


def optional(name):
    p=c.STAGE/name
    return c.read(p) if p.exists() else {}


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>真实PPO更新审计 v40</title><style>body{max-width:1060px;margin:36px auto;padding:0 24px;background:#f1f5fa;color:#243550;font:15px system-ui}.card{background:white;border:1px solid #cad8e8;border-radius:14px;padding:24px;margin:18px 0}progress{width:100%;accent-color:#5e50cc}table{width:100%;border-collapse:collapse}td,th{padding:12px;border-bottom:1px solid #dce4ee;text-align:left}small{color:#61718a}</style><h1>机器头真实PPO更新审计 · v40</h1><p>310优先精确重放，再对照312与311。每来源重放历史第291—300回合及12条已有验证。</p><section class="card"><h3 id="status">读取中</h3><progress max="30" id="bar"></progress><p id="count"></p><table><thead><tr><th>来源seed</th><th>历史回合</th><th>更新轮次</th><th>副本机器actor步数</th><th>验证/终态</th></tr></thead><tbody id="rows"></tbody></table></section><section class="card"><h3>本轮检查</h3><p>实际小批量中核对优势、概率、Adam更新方向和机器排序；分解规则与残差的影子打分，按候选数和SDPT/SCTM冲突分层。个别动作逆优势变化不能单独判为错误。</p><p>最终模型、优化器、PopArt、归一化、缓存、问题循环和全部随机数必须精确复现原终点，才接受审计结果。</p><small>副本执行既有优化器步骤并单独计数，0新增训练回合，不替换正式模型。历史训练AGV残差开启，与v39冻结诊断关闭的分布不同；310本轮末300也不同于v39选用的200。</small></section><script>async function refresh(){try{const d=await(await fetch('/data')).json();document.querySelector('#status').textContent=(d.queue.phase||'已登记')+' · '+(d.queue.status||'等待');document.querySelector('#bar').value=d.completed;document.querySelector('#count').textContent=`已重放 ${d.completed}/30 个历史回合`+(d.queue.error?' · '+d.queue.error:'');document.querySelector('#rows').innerHTML=Object.entries(d.progress).map(([s,p])=>`<tr><td>${s}</td><td>${p.episode||290}/300</td><td>${p.completed_update_cycles||0}/3</td><td>${p.copied_machine_actor_steps||0}</td><td>${p.status==='complete'?'精确终态通过':(p.phase||'等待')+' '+(p.validation_completed||0)+'/12'}</td></tr>`).join('')}catch(e){document.querySelector('#status').textContent=e.message}}refresh();setInterval(refresh,5000);</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            progress={str(s):optional(f'progress/seed_{s}.json') for s in (310,312,311)}
            data=dict(queue=optional('queue.json'),progress=progress,completed=sum(p.get('completed',0) for p in progress.values()))
            body=json.dumps(data,ensure_ascii=False).encode() if self.path.startswith('/data') else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8' if self.path.startswith('/data') else 'text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        except (ConnectionAbortedError,ConnectionResetError,BrokenPipeError):pass
    def log_message(self,*args):pass


if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);url=f'http://127.0.0.1:{server.server_port}/'
    c.atomic(c.STAGE/'live.json',dict(url=url,pid=os.getpid()));print(url,flush=True);server.serve_forever()
