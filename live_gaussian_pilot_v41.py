"""Read-only six-model pilot progress and live training/validation curves."""
import json
import os
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import gaussian_pilot_v41 as c


def optional(path):
    path=c.STAGE/path
    return c.read(path) if path.exists() else {}


def data():
    models={}
    for seed in c.SEEDS:
        for arm in c.ARMS:
            folder=c.folder(arm,seed);progress=optional(folder.relative_to(c.STAGE)/'progress.json')
            def readlines(name):
                path=folder/name
                if not path.exists():return []
                out=[]
                for line in path.read_text(encoding='utf8').splitlines():
                    try:out.append(json.loads(line))
                    except json.JSONDecodeError:pass
                return out
            models[f'{arm}/{seed}']=dict(progress=progress,history=[dict(episode=r['episode'],ttc=r['ttc']) for r in readlines('history.jsonl')],
                validation=[dict(episode=r['episode'],mean_ttc=r['mean_ttc']) for r in readlines('validation.jsonl')])
    return dict(queue=optional('queue.json'),models=models,completed=sum(v['progress'].get('episode',0) for v in models.values()),
        policy_gate=optional('preflight/policy_checks.json'),prefix_gate=optional('preflight/formal_prefix_gate.json'))


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Gaussian机器规则配对短训 v41</title><style>body{max-width:1180px;margin:32px auto;padding:0 24px;background:#f1f5fa;color:#243550;font:15px system-ui}.card{background:white;border:1px solid #cbd8e8;border-radius:14px;padding:24px;margin:18px 0}table{width:100%;border-collapse:collapse}th,td{padding:10px;border-bottom:1px solid #dce5ef;text-align:left}progress{width:100%;accent-color:#6055cc}.plots{display:grid;grid-template-columns:1fr 1fr;gap:16px}.plot{border:1px solid #d6e0ed;border-radius:10px;padding:12px}svg{width:100%;height:190px}small{color:#60718c}.baseline{color:#3084c6}.joint{color:#d15c49}</style><h1>Gaussian机器规则联合策略 · v41</h1><p>原候选 vs 高斯权重＋条件分类残差；3个新训练seed × 两组 × 300回合，正式预算1800回合。</p><section class="card"><h3 id="status">读取中</h3><progress id="bar" max="1800"></progress><p id="count"></p><p id="gate"></p><table><thead><tr><th>模型</th><th>回合</th><th>已提交</th><th>更新轮次</th><th>状态</th></tr></thead><tbody id="rows"></tbody></table></section><section class="card"><h3>完整训练曲线与固定验证</h3><p><span class="baseline">蓝：原候选</span> · <span class="joint">橙：联合策略</span>。训练TTC随抽样工况变化，固定验证覆盖全部6种故障工况。</p><div class="plots" id="plots"></div></section><section class="card"><h3>预先固定的比较规则</h3><p>两组相同初始化、公开状态与奖励、MS=1；AGV残差均关闭，机器残差保留。候选机器使用σ=1的三维高斯权重采样，PPO记录高斯与条件分类的联合log-prob。</p><p>每100回合验证；在第200/300回合中按固定验证TTC选模，同时报告第300回合。全部6个模型锁定后才评测5个新实例×6工况。</p><p>selected和final均须平均TTC改善至少3%、至少两个seed改善、最差seed退化不超过2%，才具备后续完整训练依据。本控制器不自动追加2000回合，也不宣称超过Lei。</p><small>前8回合工程预检计入正式300回合；合成概率/梯度/优化器检查不增加环境训练回合。所有正负结果保留。</small></section><script>function chart(d,seed,type){let rows=['baseline','gaussian_joint'].map(a=>d.models[a+'/'+seed][type]);let value=type==='history'?'ttc':'mean_ttc';let vals=rows.flat().map(r=>r[value]);if(!vals.length)return '<svg viewBox="0 0 500 190"><text x="15" y="95" fill="#7b8ca5">等待记录</text></svg>';let lo=0,hi=Math.max(...vals)*1.05||1;let axis='<path d="M45 12V160H488" fill="none" stroke="#bbcbdc"/><text x="5" y="20" font-size="10">'+hi.toFixed(0)+'</text><text x="30" y="165" font-size="10">0</text><text x="460" y="180" font-size="10">300回合</text>';return '<svg viewBox="0 0 500 190">'+axis+rows.map((rr,i)=>{let points=rr.map(r=>(45+r.episode/300*440)+','+(160-r[value]/hi*145));return '<polyline fill="none" stroke="'+(i?'#d15c49':'#3084c6')+'" stroke-width="1.6" points="'+points.join(' ')+'"/>'+rr.filter(r=>type==='validation').map(r=>'<circle cx="'+(45+r.episode/300*440)+'" cy="'+(160-r[value]/hi*145)+'" r="3" fill="'+(i?'#d15c49':'#3084c6')+'"/>').join('')}).join('')+'</svg>'}async function refresh(){try{let d=await(await fetch('/data')).json();document.querySelector('#status').textContent=(d.queue.phase||'预登记')+' · '+(d.queue.status||'等待');document.querySelector('#bar').value=d.completed;document.querySelector('#count').textContent=`已完成 ${d.completed}/1800 正式训练回合`+(d.queue.error?' · '+d.queue.error:'');document.querySelector('#gate').textContent='概率/梯度预检：'+(d.policy_gate.status||'等待')+'；首对实际更新/恢复预检：'+(d.prefix_gate.status||'等待');document.querySelector('#rows').innerHTML=Object.entries(d.models).map(([key,v])=>{let p=v.progress;return `<tr><td>${key}</td><td>${p.episode||0}/300</td><td>${p.committed_episode||0}</td><td>${p.updates||0}</td><td>${p.status||'等待'} ${p.phase||''} ${p.phase==='validation'?(p.validation_completed||0)+'/12':''}</td></tr>`}).join('');document.querySelector('#plots').innerHTML=[410,411,412].flatMap(seed=>['history','validation'].map(type=>'<div class="plot"><b>seed'+seed+' · '+(type==='history'?'每回合训练TTC':'固定验证TTC')+'</b>'+chart(d,seed,type)+'</div>')).join('')}catch(e){document.querySelector('#status').textContent=e.message}}refresh();setInterval(refresh,5000);</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            body=json.dumps(data(),ensure_ascii=False).encode() if self.path.startswith('/data') else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8' if self.path.startswith('/data') else 'text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        except (ConnectionAbortedError,ConnectionResetError,BrokenPipeError):pass
    def log_message(self,*args):pass


if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);url=f'http://127.0.0.1:{server.server_port}/'
    c.atomic(c.STAGE/'live.json',dict(url=url,pid=os.getpid()));print(url,flush=True);server.serve_forever()
