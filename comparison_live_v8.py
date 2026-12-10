"""Read-only progress/curves for the 16 formal comparison models."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import argparse,json,os
from run_drl_comparison_v8 import STAGE,read,atomic,process_info,model_folder
from training_dashboard import read_rows

PAGE='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>v8 · GP与四类DRL对比</title><style>
body{font:15px/1.6 system-ui;margin:24px auto;padding:0 22px;max-width:1250px;background:#f4f6fa;color:#172334}h1{font-size:25px;margin-bottom:5px}.card{background:#fff;border:1px solid #dae2ed;border-radius:12px;padding:20px;margin:18px 0}.muted{color:#5e6e82;font-size:13px}.stats{display:flex;gap:35px;flex-wrap:wrap}.stats b{display:block;font-size:25px}table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{padding:8px 12px;text-align:left;border-bottom:1px solid #e8edf3}th{background:#f6f8fb}progress{width:100px;accent-color:#24659d}svg{width:100%;height:300px}select{padding:6px}#error{color:#b2382e}.scroll{overflow:auto}</style>
<h1>v8 · GP与四类DRL对比</h1><div class="muted">论文公开结构＋明确记录的本地定义 · 4方法×4场景 · 每模型seed=50、2000回合 · 验证选点后自动测试</div>
<div class="card"><b id="state">读取中</b><div id="error"></div><div class="stats"><div><b id="episodes">0 / 32000</b>正式训练回合</div><div><b id="models">0 / 16</b>完成训练的模型</div><div><b id="tests">0 / 1320</b>DRL正式测试排程</div><div><b>1320</b>已完成的公开GP表达式排程</div></div></div>
<div class="card scroll"><table><thead><tr><th>方法</th><th>场景</th><th>状态</th><th>训练回合</th><th>更新</th><th>最佳验证回合</th><th>测试排程</th></tr></thead><tbody id="rows"></tbody></table></div>
<div class="card"><label>查看曲线 <select id="choose"></select></label> <label><input id="training" type="checkbox" checked>训练回合TTC</label> <label><input id="validation" type="checkbox" checked>固定实例验证TTC</label><svg id="plot" viewBox="0 0 1000 300"></svg><div class="muted">灰线为变化工况下的训练回合，蓝线为固定验证实例均值；TTC越低越好。未完成测试不显示为最终结果。</div></div><div class="muted" id="updated"></div>
<script>
let data;const $=x=>document.getElementById(x);const labels={nominal:'新工件到达',breakdown:'机器故障',rework:'工件返工',transport:'模糊运输'};
function plot(){if(!data)return;let row=data.models.find(x=>x.id==$('choose').value);if(!row)return;let h=$('training').checked?row.history:[],v=$('validation').checked?row.validation:[];let all=[...h.map(x=>[x.episode,x.ttc]),...v.map(x=>[x.episode,x.mean_ttc])];if(!all.length){$('plot').innerHTML='<text x="40" y="150">尚无曲线数据</text>';return}let lo=Math.min(...all.map(x=>x[1])),hi=Math.max(...all.map(x=>x[1]));let point=(x,y)=>(60+900*x/2000)+','+(250-220*(y-lo)/Math.max(hi-lo,1));let line=(a,key,color,width)=>'<polyline fill="none" stroke="'+color+'" stroke-width="'+width+'" points="'+a.map(x=>point(x.episode,x[key])).join(' ')+'"/>';$('plot').innerHTML='<line x1="60" y1="250" x2="960" y2="250" stroke="#cbd5e1"/>'+line(h,'ttc','#b9c4d0',1)+line(v,'mean_ttc','#24659d',2.6)+'<text x="0" y="25">'+Math.round(hi)+'</text><text x="0" y="260">'+Math.round(lo)+'</text><text x="60" y="285">0</text><text x="910" y="285">2000回合</text>';}
async function refresh(){try{data=await(await fetch('/api/status',{cache:'no-store'})).json();let p=data.pipeline;$('state').textContent=({running:'后台队列运行中',running_with_errors:'队列运行中，部分任务失败',complete:'训练和评测全部完成',failed:'队列存在失败任务',interrupted:'后台队列已中断'}[p.status]||'准备中');$('episodes').textContent=data.episodes+' / 32000';$('models').textContent=data.trained+' / 16';$('tests').textContent=data.tests+' / 1320';$('error').textContent=data.errors.join('；');$('rows').innerHTML=data.models.map(x=>'<tr><td>'+x.method+'</td><td>'+labels[x.family]+'</td><td>'+x.phase+'</td><td><progress max="2000" value="'+(x.progress.episode||0)+'"></progress> '+(x.progress.episode||0)+'/2000</td><td>'+(x.progress.updates||0)+'</td><td>'+(x.progress.best_episode||'—')+'</td><td>'+x.evaluation.completed+'/'+x.evaluation.total+'</td></tr>').join('');if(!$('choose').options.length)$('choose').innerHTML=data.models.map(x=>'<option value="'+x.id+'">'+x.method+' · '+labels[x.family]+'</option>').join('');plot();$('updated').textContent='每5秒刷新 · '+new Date().toLocaleTimeString()}catch(e){$('state').textContent='暂时无法读取进度：'+e.message}}
$('choose').onchange=plot;$('training').onchange=plot;$('validation').onchange=plot;refresh();setInterval(refresh,5000);
</script></html>'''

def snapshot():
    p=read(STAGE/'comparison_pipeline.json');models=[];errors=[]
    if p.get('status','').startswith('running') and not process_info(p['coordinator_pid'])['alive']:p=dict(p,status='interrupted')
    phases=dict(queued='排队中',train='训练/验证',evaluate_pending='等待评测',evaluate='评测中',complete='完成',failed='失败')
    for family in ('nominal','breakdown','rework','transport'):
        for method in ('Luo','Park','Li','Lei'):
            folder=model_folder(method,family);progress=read(folder/'progress.json')
            job=next((x for x in p.get('jobs',[]) if x['method']==method and x['family']==family),{})
            phase=phases.get(job.get('phase'),'排队中')
            ev=read(STAGE/'comparison_evaluation'/method/family/'progress.json')
            worker=next((x for x in p.get('workers',[]) if x['method']==method and x['family']==family),None)
            if worker:
                live=process_info(worker['pid'])
                if not live['alive'] or live.get('creation')!=worker.get('creation'):phase='进程已退出，等待队列核对'
            if job.get('phase')=='failed':errors.append(f'{method}/{family}：查看该任务日志')
            history,_=read_rows(folder/'history.jsonl');validation,_=read_rows(folder/'validation.jsonl')
            models.append(dict(id=method+'|'+family,method=method,family=family,phase=phase,progress=progress,
                evaluation=dict(completed=ev.get('completed',0),total=150 if family=='transport' else 60),
                history=[dict(episode=x['episode'],ttc=x['ttc']) for x in history],
                validation=[dict(episode=x['episode'],mean_ttc=x['mean_ttc']) for x in validation]))
    return dict(pipeline=p,models=models,errors=errors,episodes=sum(x['progress'].get('episode',0) for x in models),
        trained=sum(x['progress'].get('status')=='complete' for x in models),tests=sum(x['evaluation']['completed'] for x in models))

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        api=self.path.split('?')[0]=='/api/status';data=json.dumps(snapshot()).encode() if api else PAGE.encode('utf8')
        self.send_response(200);self.send_header('Content-Type','application/json' if api else 'text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):pass
    def log_message(self,*args):pass

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=0);a=p.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
    atomic(STAGE/'comparison_live_server.json',dict(url=f'http://127.0.0.1:{server.server_port}/',pid=os.getpid()))
    server.serve_forever()
