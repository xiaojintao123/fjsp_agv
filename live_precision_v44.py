"""Read-only viewer for the bounded v44 fresh-stream diagnostic."""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import value_precision_v44 as c


def data():
    plan = c.read(c.STAGE / 'plan.json')
    queue = c.read(c.STAGE / 'queue.json') if (c.STAGE / 'queue.json').exists() else dict(status='preflight')
    jobs = []
    for spec in plan['jobs']:
        p = c.STAGE / 'progress' / (c.key(spec) + '.json')
        jobs.append(dict(job=c.key(spec), stratum=spec['stratum'], completed=c.completed(spec),
            total=len(spec['machine_ids']) * 32, progress=c.read(p) if p.exists() else {}))
    summary = None
    if (c.STAGE / 'summary.json').exists():
        s = c.read(c.STAGE / 'summary.json')
        summary = dict(precision=s['precision'], variance=s['variance'], next_direction=s['next_direction'])
    return dict(queue=queue, completed=sum(j['completed'] for j in jobs), total=1344, jobs=jobs, summary=summary)


HTML = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>条件价值精度与优势方差 v44</title><style>body{max-width:1180px;margin:32px auto;padding:0 24px;background:#f2f5fa;color:#243550;font:15px system-ui}.card{padding:24px;border:1px solid #c9d6e7;border-radius:14px;background:white;margin:18px 0}progress{width:100%;accent-color:#6156c9}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:9px;border-bottom:1px solid #dbe4ee}pre{white-space:pre-wrap}small{color:#64758a}</style>
<h1>条件价值精度与优势方差 · v44</h1><p>18个冻结根状态 · 每台机器32条全新配对随机流 · 0训练、0优化器步</p>
<section class="card"><h3 id="status">读取中</h3><progress id="bar" max="1344"></progress><p id="count"></p><table><thead><tr><th>根状态</th><th>候选层</th><th>续跑</th><th>完整配对随机流</th><th>状态</th></tr></thead><tbody id="jobs"></tbody></table></section>
<section class="card"><h3>固定预算与解释边界</h3><p>复用v43全部18个状态和原候选参数，固定当前任务，AGV及未来策略正常响应。32条新流全部跑完，共1344条新续跑，另有3条旧轨迹桥接。不因结果追加流、训练或更换seed。</p><p>新流按8/16/32观察收敛；既有v43结果只作已暴露参考。主条件价值区间采用固定32流与近似Student-t校正，区分效应近零与估计不清。</p><p>前16流拟合条件基线，后16流评价，反向再做一次。检查均值梯度不变、优势/梯度方差的来源和留出方差是否降低。仿真拟合基线是诊断工具，通过也不代表实际TTC改善或允许直接部署。</p><small>固定训练根状态不覆盖六种固定工况；区间为有限样本Monte Carlo近似，不是独立训练seed的不确定性。本轮不修改公开奖励、gamma/lambda/MS/sigma或正式模型。</small></section>
<section class="card"><h3>完整结果</h3><pre id="summary">等待全部结果与复核</pre></section>
<script>async function refresh(){try{let d=await(await fetch('/data')).json();document.querySelector('#status').textContent=d.queue.status+' · '+(d.queue.phase||'')+(d.queue.error?' · '+d.queue.error:'');document.querySelector('#bar').value=d.completed;document.querySelector('#count').textContent='已完成 '+d.completed+'/1344 条新续跑';document.querySelector('#jobs').innerHTML=d.jobs.map(j=>'<tr><td>'+j.job+'</td><td>'+j.stratum+'</td><td>'+j.completed+'/'+j.total+'</td><td>'+(j.progress.complete_paired_streams||0)+'/32</td><td>'+(j.progress.status||'等待')+'</td></tr>').join('');if(d.summary)document.querySelector('#summary').textContent=JSON.stringify(d.summary,null,2)}catch(e){document.querySelector('#status').textContent=e.message}}refresh();setInterval(refresh,5000)</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            is_data = self.path.startswith('/data')
            body = json.dumps(data(), ensure_ascii=False).encode() if is_data else HTML.encode()
            self.send_response(200); self.send_header('Content-Type', 'application/json; charset=utf-8' if is_data else 'text/html; charset=utf-8')
            self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.wfile.write(body)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError): pass

    def log_message(self, *_): pass


if __name__ == '__main__':
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    url = f'http://127.0.0.1:{server.server_port}/'
    c.atomic(c.STAGE / 'live.json', dict(url=url, pid=os.getpid()))
    print(url, flush=True); server.serve_forever()
