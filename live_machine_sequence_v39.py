"""Read-only live status for frozen source310/source312 sequence diagnosis."""
import json
import os
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import machine_sequence_v39 as c


def optional(path):
    p=c.STAGE/path
    return c.read(p) if p.exists() else {}


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>连续选机差异诊断 v39</title><style>body{max-width:1050px;margin:36px auto;padding:0 24px;background:#f3f6fa;color:#243550;font:15px system-ui}.card{background:white;border:1px solid #ccd8e7;border-radius:14px;margin:18px 0;padding:24px}progress{width:100%;accent-color:#5451c9}th,td{text-align:left;padding:12px;border-bottom:1px solid #dbe3ed}table{width:100%;border-collapse:collapse}small{color:#61718b}</style><h1>连续选机差异诊断 · v39</h1><p>对照来源310与312，纳入各自全部12个既有状态；原策略与持续机器接管各重放一次。</p><section class="card"><h3 id="status">读取中</h3><progress id="bar" max="48"></progress><p id="count"></p><p id="gate"></p><table><thead><tr><th>来源seed</th><th>完成分支</th><th>当前工况</th><th>状态</th></tr></thead><tbody id="rows"></tbody></table></section><section class="card"><h3>本轮核对</h3><p>每个分支须精确复现v38全部动作、奖励、value和终态。记录规则、残差与归一化的影子排序，积分拖期在加工、机器排队、维修和运输/派车环节中的累计量。</p><p>物理状态记账用于解释拖期在哪里累积，不直接当作隔离的因果贡献。两来源的起始时点和剩余干预长度不同，完整保留全部正负结果。</p><small>共48次冻结续跑，首个状态两分支预检复用，无额外训练、优化器更新或正式模型替换。</small></section><script>async function refresh(){try{const d=await(await fetch('/data')).json();document.querySelector('#status').textContent=(d.queue.phase||'已登记')+' · '+(d.queue.status||'等待');document.querySelector('#bar').value=d.completed;document.querySelector('#count').textContent=`已完成 ${d.completed}/48 条精确重放`+(d.queue.error?' · '+d.queue.error:'');document.querySelector('#gate').textContent=d.gate.status==='passed'?'两分支精确重放、拖期分解与机器空闲/AGV等待恒等式预检已通过':'等待预检';document.querySelector('#rows').innerHTML=Object.entries(d.progress).map(([s,p])=>`<tr><td>${s}</td><td>${p.completed||0}/24</td><td>${p.case_index===undefined?'—':p.case_index}</td><td>${p.status||'等待'}</td></tr>`).join('')}catch(e){document.querySelector('#status').textContent=e.message}}refresh();setInterval(refresh,5000);</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            progress={str(s):optional(f'progress/seed_{s}.json') for s in (310,312)}
            data=dict(queue=optional('queue.json'),progress=progress,completed=sum(p.get('completed',0) for p in progress.values()),gate=optional('preflight/gate.json'))
            body=json.dumps(data,ensure_ascii=False).encode() if self.path.startswith('/data') else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8' if self.path.startswith('/data') else 'text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        except (ConnectionAbortedError,ConnectionResetError,BrokenPipeError):pass
    def log_message(self,*args):pass


if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    url=f'http://127.0.0.1:{server.server_port}/';c.atomic(c.STAGE/'live.json',dict(url=url,pid=os.getpid()));print(url,flush=True);server.serve_forever()
