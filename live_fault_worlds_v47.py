"""Read-only progress for finite future-fault worlds; no training controls."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import os
import fault_worlds_v47 as c

HTML='''<!doctype html><meta charset="utf-8"><title>未来故障与预测偏差 v47</title><style>body{max-width:1100px;margin:32px auto;background:#f3f6fb;color:#243550;font:16px system-ui}section{background:white;border:1px solid #c8d4e5;border-radius:14px;padding:24px;margin:18px 0}progress{width:100%;accent-color:#5954c7}pre{white-space:pre-wrap}</style><h1>未来故障与预测偏差 · v47</h1><p>6个冻结根 · 每根8个故障世界×4策略流 · 主模型/辅助头0更新</p><section><h3 id="status">读取中</h3><progress id="bar"></progress><p id="count"></p><pre id="jobs"></pre></section><section><h3>只重采样未来</h3><p>保留当前队列、任务、加工进度、已有维修和工件流。健康机器未来故障残余时间按原生指数分布重抽；所有当前输入及概率必须不变。原RNG重放6条，确认一致后才开展新世界。</p><p>这仅隔离未来故障的一部分，世界平均不是完整仅观测条件价值的真值。不会向模型提供未来日历，不启动训练。</p></section><section><h3>结果</h3><pre id="results">等待全量数据</pre></section><script>async function tick(){try{let d=await(await fetch('/data')).json();document.querySelector('#status').textContent=d.queue.status+' · '+(d.queue.phase||'')+(d.queue.error||'');bar.max=d.total;bar.value=d.completed;count.textContent='已完成 '+d.completed+'/'+d.total+' 条新续跑；准备通过 '+d.prepared+'/3 source';jobs.textContent=JSON.stringify(d.queue.active||[],null,2);if(d.summary)results.textContent=JSON.stringify(d.summary.rows.map(r=>({seed:r.seed,case:r.case_index,prediction:r.primary_prediction,old_world:r.old_fixed_world_mean,kernel_mean:r.fault_kernel_ordinary_mean,SE:r.world_cluster_SE,interval:r.approx_Bonferroni6_95_interval,remaining:r.discrepancy_not_explained_by_this_future_fault_kernel})),null,2)}catch(e){document.querySelector('#status').textContent=e.message}}tick();setInterval(tick,4000)</script>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            data=dict(queue=c.read(c.STAGE/'queue.json') if (c.STAGE/'queue.json').exists() else dict(status='registered'),
                completed=len(list((c.STAGE/'results').glob('*/*/m*_r*.json.gz'))),total=c.read(c.STAGE/'plan.json')['total_continuations'],
                prepared=len(list((c.STAGE/'progress').glob('prepare_*.json'))),
                summary=c.read(c.STAGE/'summary.json') if (c.STAGE/'summary.json').exists() else None)
            is_data=self.path.startswith('/data');body=c.previous.prior.json.dumps(data,ensure_ascii=False).encode() if is_data else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8' if is_data else 'text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        except (ConnectionResetError,ConnectionAbortedError,BrokenPipeError):pass
    def log_message(self,*_):pass


if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);c.atomic(c.STAGE/'live.json',dict(url=f'http://127.0.0.1:{server.server_port}/',pid=os.getpid()));server.serve_forever()
