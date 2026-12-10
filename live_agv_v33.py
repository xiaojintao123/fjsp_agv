"""Read-only progress and aggregate tables for AGV factorial diagnosis."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
import time
import agv_common_v33 as c

HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>AGV 残差与采样拆分 · v33</title>
<style>body{margin:0;background:#f3f5fb;color:#24324e;font:15px system-ui}main{max-width:1160px;margin:32px auto;padding:0 24px}.card{background:white;border:1px solid #d8e0ed;border-radius:14px;padding:22px;margin:18px 0}h1{font-size:27px}h3{margin-top:0}small{color:#738198}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:12px;border-bottom:1px solid #e9eef7}th{color:#65768f}progress{width:100%;accent-color:#6952d7}#status{color:#5b46b9}.tag{background:#e9e7fc;padding:6px 10px;border-radius:8px;color:#6046a8}</style>
<main><span class="tag">固定网络诊断 · 不增加训练回合</span><h1>AGV 残差与采样策略拆分 · v33</h1><p>3 个训练来源 seed × 6 种故障工况；先做开发集配对诊断，再在新实例上验证候选。所有模型与归一化固定。</p>
<section class="card"><h3 id="status">读取进度…</h3><p id="count"></p><progress id="bar" max="990"></progress><p id="current"></p><small>共 540 次开发诊断 + 450 次新实例验证；其中预检的 15 次复用。0 个训练回合、0 次优化器更新。</small></section>
<section class="card"><h3>残差 × 采样方式</h3><p>每格显示平均 TTC / 已完成仿真数。未配齐时不可据此比较优劣。</p><table><thead><tr><th>AGV 残差</th><th>贪心</th><th>纯 softmax</th><th>softmax+5%均匀</th><th>高斯权重 σ=1</th></tr></thead><tbody id="factor"></tbody></table><p id="bounded"></p></section>
<section class="card"><h3>候选的新实例验证</h3><p id="primary">完成开发诊断后锁定主候选，再打开新实例。</p><table><thead><tr><th>方法</th><th>完成 / 90</th><th>平均 TTC</th></tr></thead><tbody id="confirmation"></tbody></table></section>
<section class="card"><h3>比较范围</h3><p>任务与机器保持贪心；只切换 AGV 残差和执行采样。关闭残差与 ±0.25 幅度限制均为明确的本地候选。原版和 Lei 的现有检查点保留为对照。</p><p>5% 均匀混合不改变贪心排序。冻结模型的随机执行诊断不能证明采样如何影响了训练；后者需要另做配对短训。本轮不自动启动训练。</p><p id="outcome"></p></section></main>
<script>const names={attention:'原注意力版',zero:'关闭 AGV 残差',bounded:'限制 AGV 残差幅度',original:'原复现版',Lei:'Lei 本地改造版'};let fmt=x=>x?.mean==null?'—':`${x.mean.toFixed(2)} / ${x.n}`;
async function refresh(){try{let d=await(await fetch('/data')).json();document.getElementById('status').textContent=d.queue.status+(d.queue.error?' · '+d.queue.error:'');document.getElementById('count').textContent=`完成 ${d.done}/990 次 · 开发 ${d.development}/540 · 新实例 ${d.confirmation}/450`;document.getElementById('bar').value=d.done;document.getElementById('current').textContent='当前：'+(d.queue.current||'准备中');document.getElementById('factor').innerHTML=['on','off'].map(r=>`<tr><td>${r==='on'?'保留':'关闭'}</td>`+['greedy','softmax','mix5','gaussian'].map(s=>`<td>${fmt(d.groups[r+'/'+s])}</td>`).join('')+'</tr>').join('');document.getElementById('bounded').textContent='限幅候选（贪心）：'+fmt(d.groups['bounded/greedy']);document.getElementById('confirmation').innerHTML=Object.keys(names).map(a=>`<tr><td>${names[a]}</td><td>${d.confirm[a]?.n||0}/90</td><td>${d.confirm[a]?.mean?.toFixed(2)||'—'}</td></tr>`).join('');if(d.lock)document.getElementById('primary').textContent='主候选已在新实例打开前固定：'+names[d.lock.primary]+'；另一个候选也完整报告。';if(d.summary)document.getElementById('outcome').textContent='全部完成。后续短训候选门槛：'+(d.summary.short_training_candidate_gate?'通过':'未通过')+'；本轮没有启动新训练。'}catch(e){document.getElementById('status').textContent='等待数据 '+e.message}}
refresh();setInterval(refresh,4000);</script></html>'''


def data():
    groups={};confirm={};nd=nc=0
    for path in (c.STAGE/'development').glob('seed_*/*.json'):
        r=c.read(path);groups.setdefault(r['residual']+'/'+r['sampler'],[]).append(r['ttc']);nd+=1
    for path in (c.STAGE/'confirmation').glob('*/seed_*/*.json'):
        r=c.read(path);confirm.setdefault(r['method'],[]).append(r['ttc']);nc+=1
    stat=lambda values:{k:dict(n=len(v),mean=sum(v)/len(v)) for k,v in values.items()}
    return dict(queue=c.read(c.STAGE/'queue.json') if (c.STAGE/'queue.json').exists() else dict(status='queued'),
        done=nd+nc,development=nd,confirmation=nc,groups=stat(groups),confirm=stat(confirm),
        lock=c.read(c.STAGE/'candidate_lock.json') if (c.STAGE/'candidate_lock.json').exists() else None,
        summary=c.read(c.STAGE/'summary.json') if (c.STAGE/'summary.json').exists() else None)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            payload=json.dumps(data(),ensure_ascii=False).encode() if self.path.startswith('/data') else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8' if self.path.startswith('/data') else 'text/html; charset=utf-8')
            self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(payload)
        except (ConnectionAbortedError,ConnectionResetError,BrokenPipeError):pass
    def log_message(self,*args):pass


if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    url=f'http://127.0.0.1:{server.server_port}/'
    c.atomic(c.STAGE/'live.json',dict(url=url,pid=os.getpid(),started=time.time()))
    print(url,flush=True);server.serve_forever()
