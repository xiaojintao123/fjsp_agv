"""Read-only localhost progress for the v23 frozen semantic comparison."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
import statistics as st
import time

STAGE=Path(__file__).resolve().parent/'experiments/eatp_semantics_20261111'


def read(p):return json.loads(Path(p).read_text(encoding='utf8'))


def data():
    rows=[read(p) for p in (STAGE/'evaluation').glob('*/seed_*/*/case_*.json')]
    groups={}
    for r in rows:groups.setdefault((r['method'],r['training_seed'],r['instance_seed'],r['case_index']),{})[r['semantic']]=r['ttc']
    summary=[]
    for method in ('A','Lei'):
        complete=[v for k,v in groups.items() if k[0]==method and len(v)==3]
        for semantic in ('literal','pickup_prefix','current_forecast'):
            avg=st.mean(v[semantic] for v in complete) if complete else None
            baseline=st.mean(v['literal'] for v in complete) if complete else None
            summary.append(dict(method=method,semantic=semantic,n=len(complete),mean_ttc=avg,
                                change_pct=(avg/baseline-1)*100 if baseline else None))
    done=(STAGE/'completion_audit.json').exists()
    return dict(completed=len(rows),total=216,preflight_completed=len(list((STAGE/'preflight').glob('*.json'))),
                status='complete' if done else 'error' if (STAGE/'error.json').exists() else 'running',
                active=read(STAGE/'active.json') if (STAGE/'active.json').exists() else {},summary=summary,
                seed_counts={f'{m}/{s}':sum(r['method']==m and r['training_seed']==s for r in rows)
                             for m in ('A','Lei') for s in (84,85,86)},
                result=read(STAGE/'results.json') if (STAGE/'results.json').exists() else None,
                error=read(STAGE/'error.json') if (STAGE/'error.json').exists() else None,now=time.time())


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EATP全状态语义对照 · v23</title>
<style>body{font:16px system-ui,sans-serif;color:#26334b;background:#f3f6fb;max-width:1100px;margin:32px auto;padding:0 20px}h1{font-size:27px}p{line-height:1.7;color:#64728a}.cards{display:flex;gap:16px;flex-wrap:wrap}.card,section{background:white;border:1px solid #dce3ee;border-radius:12px;padding:20px;margin:18px 0}.card{flex:1;min-width:180px}.v{font-size:30px;font-weight:700;color:#3e58d4;margin-top:10px}progress{width:100%;height:16px}table{width:100%;border-collapse:collapse}td,th{padding:12px;text-align:left;border-bottom:1px solid #e5ebf3}th{color:#64728a}#notice{background:#eaf0ff;border-radius:10px;padding:16px;line-height:1.7}small{color:#748096}</style>
<h1>EATP全状态同步 · 固定模型语义对照</h1><p>v23 · 主方法A与Lei · 训练seed 84 / 85 / 86 · 全部6种故障工况 · 新实例82000 / 82001</p>
<div class="cards"><div class="card">完整排程<div class="v" id="count">0 / 216</div></div><div class="card">原结果精确重放<div class="v" id="preflight">0 / 6</div></div><div class="card">新增训练回合<div class="v">0</div></div><div class="card">状态<div class="v" id="status">准备中</div></div></div>
<progress id="bar" max="216" value="0"></progress><p id="active"></p><div id="notice">同步切换SF4/SF5/SF6、critic与SEAT。模型和原归一化快照冻结；TS/MS/AS=5/1/5、σ=1。改变语义可能造成输入分布变化，结果不等于重训效果。</div>
<section><h3>已完整配对组的阶段性结果</h3><table><thead><tr><th>方法</th><th>EATP语义</th><th>配对组</th><th>平均TTC</th><th>相对该方法现行定义</th></tr></thead><tbody id="summary"></tbody></table><p><small>每组须三个语义全部完成后才计入。变化负值表示TTC下降；阶段性结果不用于中止或删除分支。</small></p></section>
<section><h3>各模型进度</h3><table><tbody id="models"></tbody></table></section><p id="updated"></p>
<script>const names={literal:'现行式(6)字面定义',pickup_prefix:'取料前缀',current_forecast:'当前就绪预测'};async function update(){try{let d=await(await fetch('/data',{cache:'no-store'})).json();document.querySelector('#count').textContent=d.completed+' / '+d.total;document.querySelector('#preflight').textContent=d.preflight_completed+' / 6';document.querySelector('#bar').value=d.completed;document.querySelector('#status').textContent=d.status==='complete'?'已完成':d.status==='error'?'检查报错':d.preflight_completed<6?'精确重放':'排程评估';let a=d.active;document.querySelector('#active').textContent=d.status==='complete'?'216次排程已完成并保留。':a.semantic?(a.method+' · seed '+a.training_seed+' · 实例 '+a.instance_seed+' · 新工件 '+a.case.jnew+' · Ag '+a.case.Ag+' · '+names[a.semantic]):'先检查6个冻结模型与原排程一致。';document.querySelector('#summary').innerHTML=d.summary.map(r=>'<tr><td>'+r.method+'</td><td>'+names[r.semantic]+'</td><td>'+r.n+' / 36</td><td>'+(r.mean_ttc===null?'—':r.mean_ttc.toFixed(2))+'</td><td>'+(r.change_pct===null?'—':(r.change_pct>0?'+':'')+r.change_pct.toFixed(2)+'%')+'</td></tr>').join('');document.querySelector('#models').innerHTML=Object.entries(d.seed_counts).map(([m,n])=>'<tr><td>'+m+'</td><td>'+n+' / 36</td></tr>').join('');if(d.result)document.querySelector('#notice').textContent='取料前缀短训提名门槛：'+(d.result.prefix_short_training_nominated?'通过，需另行明确短训方案':'未通过，不启动短训')+'。本轮新增训练0回合，原主结果保留。';if(d.error)document.querySelector('#active').textContent=JSON.stringify(d.error);document.querySelector('#updated').textContent='最近刷新：'+new Date().toLocaleTimeString();}catch(e){document.querySelector('#status').textContent='刷新中'}}update();setInterval(update,5000)</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        try:
            if self.path.split('?')[0]=='/data':body=json.dumps(data(),ensure_ascii=False).encode();kind='application/json; charset=utf-8'
            else:body=HTML.encode();kind='text/html; charset=utf-8'
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        except (ConnectionResetError,BrokenPipeError):pass


if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    (STAGE/'monitor.json').write_text(json.dumps(dict(pid=os.getpid(),url=f'http://127.0.0.1:{server.server_port}/')),encoding='utf8')
    server.serve_forever()
