"""Read-only v34 finite diagnostic progress viewer."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
import role_gap_v34 as c

HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>任务与机器差距诊断 · v34</title><style>body{background:#f2f5fa;color:#273850;font:15px system-ui;margin:32px auto;max-width:1120px;padding:0 24px}.card{background:white;padding:24px;border-radius:14px;border:1px solid #d5deeb;margin:18px 0}table{border-collapse:collapse;width:100%}th,td{padding:12px;text-align:left;border-bottom:1px solid #e1e8f2}progress{width:100%;accent-color:#6556d8}small{color:#6a7d95}</style><h1>关闭AGV残差后的任务、机器差距诊断</h1><p>冻结模型 · 0新增训练 · seed310优先 · 全部结果保留</p><section class="card"><h3 id="state">读取中</h3><progress id="bar" max="288"></progress><p id="count"></p><p id="current"></p><small>3个来源seed × 6工况 × 2个已评估实例 × 8种角色组合；每种策略携带自己的归一化，候选AGV残差始终关闭。此轮是开发诊断，不是独立测试。</small></section><section class="card"><h3>每个seed的配齐进度</h3><table><thead><tr><th>seed</th><th>完成</th><th>状态</th></tr></thead><tbody id="seeds"></tbody></table></section><section class="card"><h3>配齐锚点的平均TTC（越低越好）</h3><p>仅纳入8种组合都完成的锚点；不同组合使用完全相同的锚点集合。</p><table><thead><tr><th>换用原版的角色</th><th>平均TTC</th></tr></thead><tbody id="means"></tbody></table><p id="paired"></p></section><section class="card"><h3>诊断边界</h3><p>先检查两端是否准确复现上轮结果，再定位单个角色与联合交互。离线同状态分析分别检查RMS、规则权重和残差对排序的影响。冻结推理改善不能替代配对训练验证；原模型和Lei保持不变。</p></section><script>async function refresh(){let d=await(await fetch('/data')).json();document.querySelector('#state').textContent=d.queue.status;document.querySelector('#bar').value=d.completed;document.querySelector('#count').textContent=`已完成 ${d.completed}/288 次仿真`;document.querySelector('#current').textContent=d.queue.current_seed?`当前seed ${d.queue.current_seed}`:'';document.querySelector('#seeds').innerHTML=[310,311,312].map(s=>`<tr><td>${s}</td><td>${d.progress[s]?.completed||0}/96</td><td>${d.progress[s]?.status||'等待'}</td></tr>`).join('');document.querySelector('#means').innerHTML=Object.entries(d.means).map(([m,v])=>`<tr><td>${['任务','机器','AGV'].filter((r,i)=>m&(1<<i)).join('、')||'无（关闭AGV残差候选）'}</td><td>${v==null?'—':v.toFixed(2)}</td></tr>`).join('');document.querySelector('#paired').textContent=`当前配齐 ${d.paired}/36 个锚点。`;}refresh();setInterval(refresh,5000);</script></html>'''


def data():
    progress={s:c.read(c.STAGE/'progress'/f'seed_{s}.json') if (c.STAGE/'progress'/f'seed_{s}.json').exists() else {} for s in (310,311,312)}
    queue=c.read(c.STAGE/'queue.json') if (c.STAGE/'queue.json').exists() else dict(status='preflight')
    groups={}
    for path in (c.STAGE/'results').glob('seed_*/*.json'):
        r=c.read(path);groups.setdefault((r['training_seed'],r['case_index'],r['instance']),{})[r['mask']]=r['ttc']
    paired=[v for v in groups.values() if len(v)==8]
    return dict(queue=queue,progress=progress,completed=sum(len(v) for v in groups.values()),paired=len(paired),means={m:sum(v[m] for v in paired)/len(paired) if paired else None for m in range(8)})


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            payload=json.dumps(data(),ensure_ascii=False).encode() if self.path.startswith('/data') else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8' if self.path.startswith('/data') else 'text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(payload)
        except (ConnectionAbortedError,ConnectionResetError,BrokenPipeError):pass
    def log_message(self,*args):pass


if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    url=f'http://127.0.0.1:{server.server_port}/';c.atomic(c.STAGE/'live.json',dict(url=url,pid=os.getpid()))
    print(url,flush=True);server.serve_forever()
