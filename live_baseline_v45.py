"""Read-only progress for the finite observable-baseline experiment."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import observable_baseline_v45 as c

HTML = '''<!doctype html><meta charset="utf-8"><title>可观测条件基线 v45</title>
<style>body{max-width:1100px;margin:32px auto;background:#f3f6fb;color:#243550;font:16px system-ui}section{background:white;border:1px solid #c8d4e5;border-radius:14px;padding:24px;margin:18px 0}progress{width:100%;accent-color:#5954c7}pre{white-space:pre-wrap}</style>
<h1>可观测条件基线 · v45</h1><p>72次冻结数据采集 · 6个辅助预测头 · 18个未见实例 · 正式调度模型保持冻结</p>
<section><h3 id="state">读取中</h3><progress id="bar" max="72"></progress><p id="count"></p><pre id="active"></pre></section>
<section><h3>验证边界</h3><p>只用机器采样前已有信息，按完整实例分割，同时检验留一策略seed。测试标签不参与输入、标准化或选模。18个新状态锁定预测后，每台机器续跑8条全新策略流，AGV正常响应机器。</p><p>本轮只训练辅助基线；调度PPO更新0。通过预登记预测与方差门槛后，才考虑另行登记配对短训，不代表TTC或Lei比较改善。</p></section>
<section><h3>结果</h3><pre id="result">等待全部检验完成</pre></section>
<script>async function tick(){try{let d=await(await fetch('/data')).json();state.textContent=d.queue.status+' · '+(d.queue.phase||'')+(d.queue.error||'');bar.value=d.collection;count.textContent='冻结排程 '+d.collection+'/72；全新续跑 '+d.branches;active.textContent=JSON.stringify(d.queue.active||[],null,2);if(d.summary)result.textContent=JSON.stringify(d.summary.comparisons,null,2)+'\\n准入：'+d.summary.paired_short_training_admissible}catch(e){state.textContent=e.message}}tick();setInterval(tick,4000)</script>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            is_data = self.path.startswith('/data')
            data = dict(queue=c.read(c.STAGE / 'queue.json') if (c.STAGE / 'queue.json').exists() else dict(status='registered'),
                collection=len(list((c.STAGE / 'data').glob('*/*.pth'))) if (c.STAGE / 'data').exists() else 0,
                branches=len(list((c.STAGE / 'continuations').glob('*/m*_r*.json.gz'))),
                summary=c.read(c.STAGE / 'summary.json') if (c.STAGE / 'summary.json').exists() else None)
            body = c.json.dumps(data, ensure_ascii=False).encode() if is_data else HTML.encode()
            self.send_response(200); self.send_header('Content-Type', 'application/json; charset=utf-8' if is_data else 'text/html; charset=utf-8')
            self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.wfile.write(body)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError): pass

    def log_message(self, *_): pass


if __name__ == '__main__':
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    c.atomic(c.STAGE / 'live.json', dict(url=f'http://127.0.0.1:{server.server_port}/', pid=os.getpid()))
    server.serve_forever()
