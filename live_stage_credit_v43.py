"""Read-only live progress for v43; no control endpoints."""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import stage_credit_v43 as c


def data():
    queue = c.read(c.STAGE / 'queue.json') if (c.STAGE / 'queue.json').exists() else dict(status='registered')
    status = {}
    for phase in ('capture', 'control', 'branches'):
        status[phase] = {}
        for seed in c.SEEDS:
            p = c.STAGE / phase / f'seed_{seed}' / 'progress.json'
            status[phase][str(seed)] = c.read(p) if p.exists() else dict(status='waiting', completed=0)
    count = sum(1 for p in (c.STAGE / 'results').glob('seed_*/state_*/*.json.gz')) if (c.STAGE / 'results').exists() else 0
    return dict(queue=queue, phases=status, completed=count, total=336,
        summary=c.read(c.STAGE / 'summary.json')['all'] if (c.STAGE / 'summary.json').exists() else None)


HTML = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>顺序条件机器信用 v43</title><style>body{max-width:1100px;margin:32px auto;padding:0 24px;background:#f2f5fa;color:#243550;font:15px system-ui}.card{padding:24px;border:1px solid #c9d6e7;border-radius:14px;background:white;margin:18px 0}progress{width:100%;accent-color:#6156c9}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:10px;border-bottom:1px solid #dbe4ee}pre{white-space:pre-wrap}small{color:#64758a}</style>
<h1>顺序条件机器信用诊断 · v43</h1><p>固定当前任务 → 强制机器 → AGV重新观测并响应 · 0新增训练</p><section class="card"><h3 id="status">读取中</h3><progress id="bar" max="336"></progress><p id="count"></p><table><thead><tr><th>阶段</th><th>seed</th><th>进度</th><th>状态</th></tr></thead><tbody id="rows"></tbody></table></section><section class="card"><h3>锁定方案</h3><p>原候选baseline seed410/411/412，各抽6个真实训练状态；2/2、2/3、3/3候选层各两个。所有可选机器各8条共同初始化随机流，共336条续跑。</p><p>18条原机器/原随机流必须精确复现历史动作、奖励、价值、TTC、终态归一化和随机数，才开放替代分支。当前AGV会在机器替换后重新构造观测并采样；未来三个角色自然响应。</p><p>网络、critic噪声和PopArt冻结；归一化从同一快照按原训练流程更新。比较完整奖励、TTC、折扣回报、根GAE与原PPO真实优势/更新概率。只重放隔离副本的原3轮MUC，明确统计，不是新训练。</p><small>实际训练片段不覆盖六种固定工况；18状态与8条流不是独立训练次数。不把小样本差异直接当代码错误，不自动短训或修改正式模型。</small></section><section class="card"><h3>完成汇总</h3><pre id="summary">等待全部结果</pre></section><script>async function refresh(){try{let d=await(await fetch('/data')).json();document.querySelector('#status').textContent=d.queue.status+' · '+(d.queue.phase||'')+(d.queue.error?' · '+d.queue.error:'');document.querySelector('#bar').value=d.completed;document.querySelector('#count').textContent='已完成 '+d.completed+'/'+d.total+' 条唯一续跑；0新增训练回合';document.querySelector('#rows').innerHTML=Object.entries(d.phases).flatMap(([phase,v])=>Object.entries(v).map(([seed,p])=>'<tr><td>'+phase+'</td><td>'+seed+'</td><td>'+(p.completed||0)+'/'+(p.total||'—')+'</td><td>'+p.status+'</td></tr>')).join('');if(d.summary)document.querySelector('#summary').textContent=JSON.stringify(d.summary,null,2)}catch(e){document.querySelector('#status').textContent=e.message}}refresh();setInterval(refresh,5000)</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            is_data = self.path.startswith('/data')
            body = json.dumps(data(), ensure_ascii=False).encode() if is_data else HTML.encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8' if is_data else 'text/html; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers(); self.wfile.write(body)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError): pass

    def log_message(self, *_): pass


if __name__ == '__main__':
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    url = f'http://127.0.0.1:{server.server_port}/'
    c.atomic(c.STAGE / 'live.json', dict(url=url, pid=os.getpid()))
    print(url, flush=True); server.serve_forever()
