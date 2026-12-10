"""Read-only local progress viewer for frozen machine-choice continuations."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import json
import os
import time

STAGE=Path(__file__).resolve().parent/'experiments/machine_counterfactual_20261117'


def read(path):
    try:return json.loads(Path(path).read_text(encoding='utf8'))
    except (FileNotFoundError,json.JSONDecodeError,PermissionError):return {}


def data():
    return dict(pipeline=read(STAGE/'pipeline_status.json'),lock=read(STAGE/'snapshot_lock.json').get('continuations'),
        seeds=[dict(seed=s,anchors=read(STAGE/'anchors'/f'seed_{s}/progress.json'),
                    branches=read(STAGE/'branches'/f'seed_{s}/progress.json')) for s in (90,91,92)],
        preflight=read(STAGE/'preflight/seed_90/results.json'),result=read(STAGE/'results.json').get('summary'),time=time.time())


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>v30 机器选择反事实验证</title>
<style>body{max-width:1050px;margin:38px auto;padding:0 24px;font:16px system-ui;background:#f3f6fc;color:#24324b}article{background:white;border:1px solid #d5deed;border-radius:14px;margin:18px 0;padding:24px}h1{font-size:28px}p{line-height:1.8}table{width:100%;border-collapse:collapse}td,th{padding:12px;text-align:left;border-bottom:1px solid #e0e7f2}progress{width:100%;height:22px;accent-color:#5965df}pre{white-space:pre-wrap}</style>
<h1>机器选择反事实验证 · v30</h1><p>固定三个第2000回合模型、六故障工况、两个既有验证实例。只替换当前机器，当前任务与AGV固定，后续三个策略和归一化冻结。</p>
<article><strong id="state">读取中</strong><p id="job"></p><p id="anchors"></p><progress id="ab" max="36"></progress><p id="branches"></p><progress id="bb" max="216"></progress><p id="gate"></p></article>
<article><table><thead><tr><th>训练seed</th><th>基准排程</th><th>分支续跑</th><th>状态</th></tr></thead><tbody id="rows"></tbody></table></article>
<article><p>每条排程用独立随机源均匀抽两个多机器可选决策，预计72状态。所有状态先锁定，再续跑原选择及最多两个替代。原分支须准确复现TTC、完整后续动作/时间、奖励、完工时间和随机数；另核对共有时段的故障事件。</p><p>新增训练0回合，优化器更新0步。单点最优替代是诊断结果，不能当作可部署模型或超过Lei的成绩。有依据后才登记配对短训。</p><pre id="result"></pre><pre id="error"></pre><p id="time"></p></article>
<script>async function update(){try{let d=await(await fetch('/data',{cache:'no-store'})).json(),a=d.seeds.reduce((v,s)=>v+(s.anchors.completed||0),0),b=d.seeds.reduce((v,s)=>v+(s.branches.completed||0),0);document.querySelector('#state').textContent=({running:'验证运行中',complete:'验证已完成',failed:'验证停止，待核查'})[d.pipeline.status]||'准备中';document.querySelector('#job').textContent='当前任务：'+(d.pipeline.job||'锁定方案');document.querySelector('#anchors').textContent='基准排程 '+a+'/36（每条抽取2状态）';document.querySelector('#ab').value=a;document.querySelector('#branches').textContent='分支续跑 '+b+'/'+(d.lock||216);document.querySelector('#bb').max=d.lock||216;document.querySelector('#bb').value=b;document.querySelector('#gate').textContent=d.preflight.status==='complete'?'首状态原选择复现与替代续跑检查通过':'原选择复现检查待完成';document.querySelector('#rows').innerHTML=d.seeds.map(s=>`<tr><td>${s.seed}</td><td>${s.anchors.completed||0}/12</td><td>${s.branches.completed||0}/${s.branches.total||'待锁定'}</td><td>${s.branches.status||s.anchors.status||'queued'}</td></tr>`).join('');document.querySelector('#result').textContent=d.result?JSON.stringify(d.result,null,2):'';document.querySelector('#error').textContent=d.pipeline.error||'';document.querySelector('#time').textContent='更新于 '+new Date(d.time*1000).toLocaleString()}catch(e){document.querySelector('#error').textContent=e.message}}update();setInterval(update,5000)</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        if self.path=='/':body=HTML.encode();kind='text/html'
        elif self.path=='/data':body=json.dumps(data(),ensure_ascii=False).encode();kind='application/json'
        else:self.send_error(404);return
        self.send_response(200);self.send_header('Content-Type',kind+'; charset=utf-8');self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(body)));self.end_headers()
        try:self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):pass


if __name__=='__main__':
    STAGE.mkdir(parents=True,exist_ok=True);server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    (STAGE/'live_server.json').write_text(json.dumps(dict(pid=os.getpid(),url=f'http://127.0.0.1:{server.server_port}/')),encoding='utf8')
    server.serve_forever()
