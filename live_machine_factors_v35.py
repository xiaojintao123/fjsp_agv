"""Read-only live progress for machine-factor diagnosis and gated pilot."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
import machine_factors_v35 as c

HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>机器侧8组对照 · v35</title><style>body{background:#f2f5fa;color:#253651;font:15px system-ui;max-width:1160px;margin:30px auto;padding:0 24px}h1{font-size:27px}.card{background:white;padding:22px;border:1px solid #d4dfed;border-radius:14px;margin:18px 0}progress{width:100%;accent-color:#6655d8}th,td{text-align:left;padding:11px;border-bottom:1px solid #e0e7f1}table{border-collapse:collapse;width:100%}small{color:#6b7e97}.tag{background:#e9e7fc;color:#5644ad;border-radius:8px;padding:6px 10px}</style><span class="tag">先诊断，再新实例确认，满足门槛才短训</span><h1>机器残差 × 归一化 × 并列规则</h1><section class="card"><h3 id="status">读取状态…</h3><p id="current"></p><progress id="bar" max="288"></progress><p id="count"></p><small>开发诊断288条；seed310优先，然后311、312。候选AGV残差固定关闭，任务策略与网络固定。</small></section><section class="card"><h3>八组对照的配齐结果</h3><p id="paired"></p><table><thead><tr><th>编号</th><th>机器残差</th><th>机器归一化</th><th>严格并列规则</th><th>平均TTC</th></tr></thead><tbody id="means"></tbody></table><small>只纳入八组都已完成的相同锚点；TTC越低越好。</small></section><section class="card"><h3>候选锁定与新实例确认</h3><p id="selection">开发对照完成后按预登记规则选一个候选。</p><p id="confirmation"></p><table><thead><tr><th>方法</th><th>完成/90</th><th>平均TTC</th></tr></thead><tbody id="confirm"></tbody></table></section><section class="card"><h3>有条件的300回合配对训练</h3><p>仅当开发与新实例均通过门槛才运行：三个新训练随机序列，每对从相同既有检查点开始，各300回合；固定输入归一化。这是续训验证，不是三个新网络初始化。</p><p id="pilot"></p><table><thead><tr><th>训练seed</th><th>对照</th><th>候选</th></tr></thead><tbody id="training"></tbody></table></section><section class="card"><h3>预先固定的通过门槛</h3><p>平均TTC至少降低5%；至少2/3来源seed改善，最差seed不恶化超过2%；至少5/6工况不恶化，最差工况不恶化超过5%；配对胜率至少60%；平均论文奖励不下降。全部负结果保留，原版和Lei独立保留。</p><p id="outcome"></p></section><script>let phases={preflight:'预检',development:'八组固定模型诊断',selection:'锁定候选',fresh_confirmation:'新实例确认',confirmation_review:'检查确认门槛',paired_300_pilot:'300回合配对训练',pilot_independent_test:'短训独立测试',pilot_review:'短训复核',complete:'完成'};let arms={baseline:'关闭AGV残差的对照',candidate:'锁定的机器候选',original:'原复现版',Lei:'Lei本地实现'};async function update(){try{let d=await(await fetch('/data')).json();document.querySelector('#status').textContent=(phases[d.queue.phase]||d.queue.phase||'准备')+' · '+d.queue.status;document.querySelector('#current').textContent=(d.queue.current||'')+(d.queue.error?' · '+d.queue.error:'');document.querySelector('#bar').value=d.completed;document.querySelector('#count').textContent=`开发诊断完成 ${d.completed}/288`;document.querySelector('#paired').textContent=`八组配齐 ${d.paired}/36 个锚点`;document.querySelector('#means').innerHTML=Object.entries(d.means).map(([v,m])=>`<tr><td>${v}</td><td>${v&1?'关闭':'保留'}</td><td>${v&2?'同源原版':'候选'}</td><td>${v&4?'学习PDR':'首项'}</td><td>${m==null?'—':m.toFixed(2)}</td></tr>`).join('');if(d.lock)document.querySelector('#selection').textContent=`候选已锁定为 ${d.lock.primary_variant}，开发门槛${d.lock.development_gate.passed?'通过':'未通过'}。`;document.querySelector('#confirm').innerHTML=Object.keys(arms).map(a=>`<tr><td>${arms[a]}</td><td>${d.confirm[a]?.n||0}/90</td><td>${d.confirm[a]?.mean?.toFixed(2)||'—'}</td></tr>`).join('');document.querySelector('#confirmation').textContent=d.confirm_gate?'新实例门槛：'+(d.confirm_gate.gate.passed?'通过':'未通过'):'新实例尚未完成';document.querySelector('#training').innerHTML=[350,351,352].map(s=>`<tr><td>${s}</td><td>${d.pilot['baseline/'+s]?.episode||0}/300</td><td>${d.pilot['candidate/'+s]?.episode||0}/300</td></tr>`).join('');document.querySelector('#pilot').textContent=d.pilot_total?'已训练 '+d.pilot_total+'/1800 回合':'尚未启动训练';document.querySelector('#outcome').textContent=d.summary?'当前结果状态：'+d.summary.status:'';}catch(e){document.querySelector('#status').textContent='等待数据：'+e.message}}update();setInterval(update,5000);</script></html>'''


def data():
    queue=c.read(c.STAGE/'queue.json') if (c.STAGE/'queue.json').exists() else dict(status='registered')
    groups={};n=0
    for f in (c.STAGE/'development').glob('seed_*/*.json'):
        r=c.read(f);groups.setdefault((r['training_source'],r['case_index'],r['instance']),{})[r['variant']]=r['ttc'];n+=1
    complete=[x for x in groups.values() if len(x)==8]
    means={v:sum(x[v] for x in complete)/len(complete) if complete else None for v in range(8)}
    confirm={}
    for f in (c.STAGE/'confirmation').glob('*/seed_*/*.json'):
        r=c.read(f);confirm.setdefault(r['arm'],[]).append(r['ttc'])
    pilot={}
    for f in (c.STAGE/'pilot').glob('*/seed_*/progress.json'):
        r=c.read(f);pilot[r['arm']+'/'+str(r['seed'])]=r
    optional=lambda name:c.read(c.STAGE/name) if (c.STAGE/name).exists() else None
    return dict(queue=queue,completed=n,paired=len(complete),means=means,lock=optional('candidate_lock.json'),
        confirm={a:dict(n=len(v),mean=sum(v)/len(v)) for a,v in confirm.items()},confirm_gate=optional('confirmation_summary.json'),
        pilot=pilot,pilot_total=sum(r['episode'] for r in pilot.values()),summary=optional('summary.json'))


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            payload=json.dumps(data(),ensure_ascii=False).encode() if self.path.startswith('/data') else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8' if self.path.startswith('/data') else 'text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(payload)
        except (ConnectionAbortedError,ConnectionResetError,BrokenPipeError):pass
    def log_message(self,*args):pass


if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);url=f'http://127.0.0.1:{server.server_port}/'
    c.atomic(c.STAGE/'live.json',dict(url=url,pid=os.getpid()));print(url,flush=True);server.serve_forever()
