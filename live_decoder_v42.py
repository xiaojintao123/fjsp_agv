"""Read-only local viewer for the bounded v42 inference experiment."""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import decoder_audit_v42 as c


def data():
    plan = c.read(c.STAGE / 'plan.json')
    queue = c.read(c.STAGE / 'queue.json') if (c.STAGE / 'queue.json').exists() else dict(status='registered')
    jobs = []
    for job in plan['jobs']:
        items = c.rows(job)
        progress = c.STAGE / 'results' / job['key'] / 'progress.json'
        jobs.append(dict(key=job['key'], labels=job['labels'], completed=len(items),
            progress=c.read(progress) if progress.exists() else {},
            pairs=[dict(case_index=ci, instance=instance,
                mean=next((r['ttc'] for r in items if (r['case_index'], r['instance'], r['decoder']) == (ci, instance, 'mean')), None),
                mc32=next((r['ttc'] for r in items if (r['case_index'], r['instance'], r['decoder']) == (ci, instance, 'mc32')), None))
                for ci in range(6) for instance in plan['validation_instances']]))
    return dict(queue=queue, jobs=jobs, physical_completed=sum(j['completed'] for j in jobs),
        logical_completed=sum(j['completed'] * len(j['labels']) for j in jobs),
        summary=c.read(c.STAGE / 'summary.json') if (c.STAGE / 'summary.json').exists() else None)


HTML = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>机器解码固定模型对照 v42</title>
<style>body{max-width:1100px;margin:32px auto;padding:0 20px;background:#f2f5fa;color:#243550;font:15px system-ui}.card{background:white;border:1px solid #c8d6e6;border-radius:14px;padding:24px;margin:18px 0}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:10px;border-bottom:1px solid #dce5ef}progress{width:100%;accent-color:#6156c9}.good{color:#087c5c}.bad{color:#c44343}small{color:#62728a}</style>
<h1>机器解码固定模型对照 · v42</h1><p>均值权重选机 vs 固定32点平均机器概率选机 · 0训练、0优化器更新</p>
<section class="card"><h3 id="status">读取中</h3><progress id="bar" max="288"></progress><p id="count"></p><table><thead><tr><th>检查点</th><th>口径</th><th>排程进度</th><th>最近状态</th></tr></thead><tbody id="jobs"></tbody></table></section>
<section class="card"><h3>固定的比较规则</h3><p>六个训练模型、selected/final两种口径，9个唯一检查点。既有验证集141001/141002×全部6工况，两种解码共216条实际排程、288条逻辑结果。</p><p>32个积分点提前锁定，平均完整分类概率后选一次机器；保留机器残差、MS=1和σ=1。任务与AGV策略、网络和归一化固定，未来动作自然响应环境。</p><p>每训练组的selected与final均须平均TTC降低至少3%、至少2/3seed改善、最差seed退化不超过2%，才支持登记推理候选。本轮不是独立测试；v41负结果保留，不自动短训。</p></section>
<section class="card"><h3>完成结果</h3><div id="result">尚未全部测齐</div></section>
<script>async function refresh(){try{let d=await(await fetch('/data')).json();document.querySelector('#status').textContent=d.queue.status+(d.queue.error?' · '+d.queue.error:'');document.querySelector('#bar').value=d.logical_completed;document.querySelector('#count').textContent='逻辑结果 '+d.logical_completed+'/288；实际排程 '+d.physical_completed+'/216';document.querySelector('#jobs').innerHTML=d.jobs.map(j=>'<tr><td>'+j.key+'</td><td>'+j.labels.join(' / ')+'</td><td>'+j.completed+'/24</td><td>'+(j.progress.decoder||j.progress.status||'等待')+'</td></tr>').join('');if(d.summary){let rows=[];for(let [a,v] of Object.entries(d.summary.results))for(let [l,r]of Object.entries(v))rows.push('<tr><td>'+a+' / '+l+'</td><td>'+r.all.mean_TTC.toFixed(2)+'</td><td>'+r.all.mc32_TTC.toFixed(2)+'</td><td class="'+(r.all.TTC_change_pct<0?'good':'bad')+'">'+r.all.TTC_change_pct.toFixed(3)+'%</td><td>'+r.all.wins+'/36</td><td>'+r.gate_passed+'</td></tr>');document.querySelector('#result').innerHTML='<table><tr><th>组/口径</th><th>mean TTC</th><th>mc32 TTC</th><th>变化</th><th>胜率</th><th>门槛</th></tr>'+rows.join('')+'</table><p>'+d.summary.next_direction+'</p>'}}catch(e){document.querySelector('#status').textContent=e.message}}refresh();setInterval(refresh,5000)</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            is_data = self.path.startswith('/data')
            body = json.dumps(data(), ensure_ascii=False).encode() if is_data else HTML.encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8' if is_data else 'text/html; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass

    def log_message(self, *_):
        pass


if __name__ == '__main__':
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    url = f'http://127.0.0.1:{server.server_port}/'
    c.atomic(c.STAGE / 'live.json', dict(url=url, pid=os.getpid()))
    print(url, flush=True)
    server.serve_forever()
