"""Read-only localhost view of the frozen-policy v20 comparison."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json,os,statistics as st,time
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/fault_tie_sensitivity_20261110'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def data():
    plan=read(STAGE/'plan.json');rows=[read(p) for p in (STAGE/'evaluation').glob('seed_*/*/case_*.json')]
    paired={};seed_counts={str(s):sum(r['training_seed']==s for r in rows) for s in plan['training_seeds']}
    for r in rows:paired.setdefault((r['training_seed'],r['instance_seed'],r['case_index']),{})[r['policy']]=r['ttc']
    full=[v for v in paired.values() if len(v)==3];summary=[]
    for policy in plan['policies']:
        x=st.mean(v[policy] for v in full) if full else None;b=st.mean(v['learned_pdr'] for v in full) if full else None
        summary.append(dict(policy=policy,mean_ttc=x,change_pct=(x/b-1)*100 if b else None,
            wins=sum(v[policy]<v['learned_pdr']-1e-7 for v in full)))
    return dict(completed=len(rows),total=108,paired_groups=len(full),seed_counts=seed_counts,
        status='complete' if (STAGE/'completion_audit.json').exists() else 'running',
        active=read(STAGE/'active.json') if (STAGE/'active.json').exists() else {},summary=summary,
        results=read(STAGE/'results.json') if (STAGE/'results.json').exists() else None,now=time.time())
HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>机器并列处理配对评估 · v20</title><style>
body{font:16px system-ui,sans-serif;background:#f4f6fa;color:#23304a;margin:36px auto;max-width:1040px;padding:0 22px}h1{font-size:26px}p{color:#627086;line-height:1.7}.cards{display:flex;gap:18px}.card,section{background:white;border:1px solid #dbe2ee;border-radius:12px;padding:22px;margin:20px 0}.card{flex:1}.value{font-size:30px;font-weight:700;color:#3757d5;margin-top:10px}progress{width:100%;height:16px}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:13px;border-bottom:1px solid #e7ebf2}th{color:#66748a}small{color:#788599}.status{color:#3757d5}#notice{padding:16px;background:#edf2ff;border-radius:8px}a{color:#3757d5}</style>
<h1>机器并列处理 · 固定模型配对评估</h1><p>v20 · 参考主方法 A · 训练 seed 84 / 85 / 86 · 6 种故障工况 · 新实例 79000 / 79001</p>
<div class="cards"><div class="card">排程完成<div id="count" class="value">— / 108</div></div><div class="card">新增训练回合<div class="value">0</div></div><div class="card">当前阶段<div id="status" class="value">读取中</div></div></div><progress id="bar" max="108" value="0"></progress>
<p id="active"></p><div id="notice">仅处理最高分精确并列；保持网络、归一化快照、MS=1、σ=1 和 Lei 定义不变。</div>
<section><h3>已完整配对的阶段性结果</h3><p id="paired"></p><table><thead><tr><th>并列处理</th><th>平均 TTC</th><th>相对原网络处理</th><th>配对胜数</th></tr></thead><tbody id="summary"></tbody></table><p><small>只汇总三个分支均完成的配对组。变化负值表示 TTC 改善；阶段性结果不用于删选分支，最终判断需等待全部 108 次完成。</small></p></section>
<section><h3>各冻结模型进度</h3><table><tbody id="seeds"></tbody></table></section><p id="updated"></p>
<script>const names={learned_pdr:'原网络得分',first:'候选顺序',sctm:'SCTM 优先'};async function update(){try{let d=await(await fetch('/data',{cache:'no-store'})).json();document.querySelector('#count').textContent=d.completed+' / '+d.total;document.querySelector('#bar').value=d.completed;document.querySelector('#status').textContent=d.status==='complete'?'已完成':'排程评估';let a=d.active;document.querySelector('#active').textContent=d.status==='complete'?'全部分支已保留，完成审计和汇总。':(a.policy?'当前：seed '+a.training_seed+' · 实例 '+a.instance_seed+' · 新工件 '+a.case.jnew+' · Ag '+a.case.Ag+' · '+names[a.policy]:'正在准备');document.querySelector('#paired').textContent='已完整配对 '+d.paired_groups+' / 36 组';document.querySelector('#summary').innerHTML=d.summary.map(r=>'<tr><td>'+names[r.policy]+'</td><td>'+(r.mean_ttc===null?'—':r.mean_ttc.toFixed(2))+'</td><td>'+(r.change_pct===null?'—':(r.change_pct>0?'+':'')+r.change_pct.toFixed(2)+'%')+'</td><td>'+r.wins+' / '+d.paired_groups+'</td></tr>').join('');document.querySelector('#seeds').innerHTML=Object.entries(d.seed_counts).map(([s,n])=>'<tr><td>A · seed '+s+'</td><td>'+n+' / 36</td></tr>').join('');if(d.results){document.querySelector('#notice').textContent='SCTM 短训提名门槛：'+(d.results.short_training_eligible?'通过':'未通过')+'。本轮新增训练仍为 0，未启动重训。'}document.querySelector('#updated').textContent='最近刷新：'+new Date().toLocaleTimeString();}catch(e){document.querySelector('#status').textContent='刷新中';}}update();setInterval(update,5000);</script></html>'''
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        try:
            if self.path.split('?')[0]=='/data':body=json.dumps(data(),ensure_ascii=False).encode();kind='application/json; charset=utf-8'
            else:body=HTML.encode();kind='text/html; charset=utf-8'
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        except (ConnectionResetError,BrokenPipeError):pass
if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    (STAGE/'monitor.json').write_text(json.dumps(dict(pid=os.getpid(),url=f'http://127.0.0.1:{server.server_port}/')),encoding='utf8')
    server.serve_forever()
