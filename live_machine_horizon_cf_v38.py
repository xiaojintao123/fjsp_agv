"""Read-only progress for balanced multi-step machine interventions."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
import machine_horizon_cf_v38 as c


def optional(name):
    p=c.STAGE/name
    return c.read(p) if p.exists() else {}


def data():
    progress={s:optional(f'progress/seed_{s}.json') for s in (310,311,312)}
    return dict(queue=optional('queue.json'),progress=progress,completed=sum(x.get('completed',0) for x in progress.values()),
        gate=optional('preflight/gate.json'),summary=optional('summary.json').get('results'))


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>机器规则多步效应 · v38</title><style>body{max-width:1100px;margin:32px auto;padding:0 24px;background:#f2f5fa;color:#293950;font:15px system-ui}.card{background:white;border:1px solid #d4dfed;border-radius:14px;margin:18px 0;padding:23px}th,td{text-align:left;border-bottom:1px solid #e0e8f2;padding:12px}table{width:100%;border-collapse:collapse}progress{width:100%;accent-color:#6656d6}small{color:#708097}</style><h1>机器规则单步与多步累积效应 · v38</h1><p>36个平衡固定状态，每条基准排程一个；候选结构2/2、2/3、3/3各12个。来源seed310优先，再311、312。</p><section class="card"><h3 id="status">读取中</h3><p id="current"></p><progress id="bar" max="180"></progress><p id="count"></p><p id="gate"></p><small>180个逻辑结果：H0完整策略，H1单次原版规则，H5/H20/remaining持续作用。144次新正式续跑、36条H1复用，另1次H1工程重放。零训练、零优化器更新。</small></section><section class="card"><table><thead><tr><th>来源seed</th><th>逻辑结果</th><th>状态</th></tr></thead><tbody id="seeds"></tbody></table></section><section class="card"><h3>配齐后的时域比较</h3><table><thead><tr><th>原版规则作用时域</th><th>TTC改善状态</th><th>TTC与奖励同改善</th><th>均值TTC变化</th><th>平均接管次数</th></tr></thead><tbody id="results"></tbody></table></section><section class="card"><h3>干预与复现约束</h3><p>仅当前任务与AGV固定。未来任务和AGV正常响应新状态，只在机器有至少两个可用候选时消耗接管预算。网络与所有归一化固定，原版机器规则使用自己的保存归一化，AGV残差关闭。</p><p>H0须逐状态精确重现v37的全部后续动作、时间、奖励、value、TTC、完工时间和最终随机数；H1先直接重放首状态再复用已有结果。共有时间段外生故障保持相同，逐分支核对完整论文奖励与TTC、空闲惩罚。</p><p>不挑选效果最好时域作为最终模型，不预设收益单调。这是已有实例上的机制诊断，不是独立性能确认；不自动训练、不修改论文参数或Lei。</p></section><script>async function refresh(){try{let d=await(await fetch('/data')).json();document.querySelector('#status').textContent=(d.queue.phase||'多步反事实')+' · '+(d.queue.status||'已登记');document.querySelector('#current').textContent=(d.queue.current||'')+(d.queue.error?' · '+d.queue.error:'');document.querySelector('#bar').value=d.completed;document.querySelector('#count').textContent=`已完成 ${d.completed}/180 个逻辑结果`;document.querySelector('#gate').textContent=d.gate.status==='passed'?'H0/H1精确重放、H5预算与故障流预检已通过':'等待原分支与干预预检';document.querySelector('#seeds').innerHTML=Object.entries(d.progress).map(([s,p])=>`<tr><td>${s}</td><td>${p.completed||0}/60</td><td>${p.status||'等待'}</td></tr>`).join('');document.querySelector('#results').innerHTML=d.summary?Object.entries(d.summary).map(([h,v])=>`<tr><td>${h==='remaining'?'持续到结束':h+'次'}</td><td>${v.all.TTC_improved}/${v.all.states}</td><td>${v.all.joint_improved}</td><td>${v.all.ratio_of_mean_TTC_change_pct.toFixed(3)}%</td><td>${v.all.mean_used_machine_decisions.toFixed(1)}</td></tr>`).join(''):'<tr><td colspan="5">全部预定时域配齐后汇总。</td></tr>';}catch(e){document.querySelector('#status').textContent='等待数据 '+e.message}}refresh();setInterval(refresh,5000);</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            body=json.dumps(data(),ensure_ascii=False).encode() if self.path.startswith('/data') else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8' if self.path.startswith('/data') else 'text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        except (ConnectionAbortedError,ConnectionResetError,BrokenPipeError):pass
    def log_message(self,*args):pass


if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);url=f'http://127.0.0.1:{server.server_port}/';c.atomic(c.STAGE/'live.json',dict(url=url,pid=os.getpid()));print(url,flush=True);server.serve_forever()
