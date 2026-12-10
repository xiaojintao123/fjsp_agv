"""Read-only local viewer, no control surface or optimizer actions."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import os
import scale_baseline_v46 as c

HTML='''<!doctype html><meta charset="utf-8"><title>辅助基线尺度对照 v46</title><style>body{max-width:1150px;margin:32px auto;background:#f3f6fb;color:#243550;font:16px system-ui}section{background:white;border:1px solid #c8d4e5;border-radius:14px;padding:24px;margin:18px 0}progress{width:100%;accent-color:#5954c7}pre{white-space:pre-wrap}</style><h1>辅助基线尺度对照 · v46</h1><p>原实现 / 仅尺度统计修正 / 屏蔽尺度 · 18个辅助头 · 0次调度PPO更新</p><section><h3 id="status">读取中</h3><progress id="bar" max="36"></progress><p id="count"></p><pre id="jobs"></pre></section><section><h3>实验边界</h3><p>先复现旧头，再用12个全新实例覆盖六工况，每个实例由三个冻结策略采集。只改辅助头最后一个尺度输入，状态、奖励、主模型、MS和sigma不变。全部选模先于新测试；18根预测先于每机器8条新续跑。保留末轮和全部负结果。</p></section><section><h3>结果</h3><pre id="results">等待全部数据及核对</pre></section><script>async function tick(){try{let d=await(await fetch('/data')).json();document.querySelector('#status').textContent=d.queue.status+' · '+(d.queue.phase||'')+(d.queue.error||'');bar.value=d.schedules;count.textContent='辅助头完成 '+d.heads+'/18；新冻结排程 '+d.schedules+'/36；新续跑 '+d.continuations+'/'+(d.budget||'待根锁定');jobs.textContent=JSON.stringify(d.queue.active||[],null,2);if(d.summary)results.textContent=JSON.stringify({comparisons:d.summary.comparisons,effects:d.summary.effects,admission:d.summary.candidate_admission},null,2)}catch(e){document.querySelector('#status').textContent=e.message}}tick();setInterval(tick,4000)</script>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            is_data=self.path.startswith('/data')
            data=dict(queue=c.read(c.STAGE/'queue.json') if (c.STAGE/'queue.json').exists() else dict(status='registered'),
                heads=len(list((c.STAGE/'heads').glob('*/selection.json'))),schedules=len(list((c.STAGE/'data').glob('*/*.json'))),
                continuations=len(list((c.STAGE/'continuations').glob('*/m*_r*.json.gz'))),
                budget=c.read(c.STAGE/'prediction_lock.json')['continuation_budget'] if (c.STAGE/'prediction_lock.json').exists() else None,
                summary=c.read(c.STAGE/'summary.json') if (c.STAGE/'summary.json').exists() else None)
            body=c.prior.json.dumps(data,ensure_ascii=False).encode() if is_data else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8' if is_data else 'text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        except (ConnectionResetError,ConnectionAbortedError,BrokenPipeError):pass
    def log_message(self,*_):pass


if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    c.atomic(c.STAGE/'live.json',dict(url=f'http://127.0.0.1:{server.server_port}/',pid=os.getpid()))
    server.serve_forever()
