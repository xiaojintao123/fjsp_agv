"""Read-only live view of v37 fixed-task/AGV suffix comparisons."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
import machine_suffix_cf_v37 as c


def optional(name):
    path=c.STAGE/name
    return c.read(path) if path.exists() else {}


def data():
    seeds={s:dict(anchors=optional(f'progress/anchors_{s}.json'),branches=optional(f'progress/branches_{s}.json')) for s in (310,311,312)}
    locked=optional('snapshot_lock.json');result=optional('summary.json')
    return dict(queue=optional('queue.json'),seeds=seeds,anchors=sum(v['anchors'].get('completed',0) for v in seeds.values()),
        branches=sum(v['branches'].get('completed',0) for v in seeds.values()),states=locked.get('states'),expected_branches=locked.get('unique_continuations'),
        missing_strata=locked.get('missing_strata'),preflight=optional('preflight/native_first.json'),result=result.get('results'))


HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>固定任务AGV的选机反事实 · v37</title><style>body{max-width:1120px;margin:32px auto;padding:0 24px;background:#f2f5fa;color:#273650;font:15px system-ui}.card{padding:22px;background:white;border:1px solid #d4dfed;border-radius:14px;margin:18px 0}table{border-collapse:collapse;width:100%}td,th{padding:12px;border-bottom:1px solid #e1e8f2;text-align:left}progress{width:100%;accent-color:#6654d5}small{color:#708098}.tag{padding:6px 10px;background:#eae7fc;color:#5b48a7;border-radius:8px}</style><span class="tag">冻结模型 · 零新增训练</span><h1>固定当前任务和AGV，单独替换机器选择</h1><p>比较完整策略、候选仅规则、同源原版规则。只改变当前一次选机；后续策略照常响应新状态，网络与归一化固定，AGV残差关闭。</p><section class="card"><h3 id="status">读取中</h3><p id="current"></p><p id="anchors"></p><progress id="abar" max="36"></progress><p id="states"></p><p id="branches"></p><progress id="bbar" max="324"></progress><p id="gate"></p><small>六故障工况×两个既有实例×三个来源seed。每条排程分别抽取2/2、2/3、3/3（可用/归一化机器数）各一个状态，最多108状态。先锁定全部状态，再打开替代结果。</small></section><section class="card"><table><thead><tr><th>来源seed</th><th>基准排程</th><th>续跑分支</th><th>状态</th></tr></thead><tbody id="rows"></tbody></table></section><section class="card"><h3>完成后的配对结果</h3><table><thead><tr><th>当前选机</th><th>状态</th><th>实际换机</th><th>TTC改善</th><th>TTC和奖励同改善</th><th>均值TTC变化</th></tr></thead><tbody id="result"></tbody></table><p id="missing"></p></section><section class="card"><h3>复现检查与解释范围</h3><p>原选择分支须精确重现完整后续动作、时间、奖励、机器value、TTC、完工时间和最终随机数。替代分支核对共同时间范围内的外生故障事件。论文完整奖励与TTC、空闲惩罚逐分支核验。</p><p>同一状态选中相同机器只续跑一次，三种方法结果均保留。状态嵌套在排程和来源模型中；单次替代收益不能相加为整条新策略的收益，也不代表超越Lei。本轮不自动训练或修改模型。</p></section><script>let names={rule_only:'候选仅规则',original_rule:'同源原版规则'},phases={preflight:'原分支精确重放预检',anchors:'基准排程与分层抽样',snapshot_lock:'锁定全部状态',suffix_branches:'单次选机分支续跑',analysis:'汇总分析'};async function refresh(){try{let d=await(await fetch('/data')).json();document.querySelector('#status').textContent=(phases[d.queue.phase]||d.queue.phase||'诊断')+' · '+(d.queue.status||'准备中');document.querySelector('#current').textContent=(d.queue.current||'')+(d.queue.error?' · '+d.queue.error:'');document.querySelector('#anchors').textContent=`基准排程 ${d.anchors}/36`;document.querySelector('#abar').value=d.anchors;document.querySelector('#states').textContent=d.states==null?'状态抽样中，最多108个':'已锁定 '+d.states+' 个状态';document.querySelector('#branches').textContent=`不同机器续跑 ${d.branches}/${d.expected_branches||'待锁定'}`;document.querySelector('#bbar').max=d.expected_branches||324;document.querySelector('#bbar').value=d.branches;document.querySelector('#gate').textContent=d.preflight.status==='passed'?'首状态原分支精确重放已通过':'原分支精确重放待检查';document.querySelector('#rows').innerHTML=Object.entries(d.seeds).map(([s,v])=>`<tr><td>${s}</td><td>${v.anchors.completed||0}/12</td><td>${v.branches.completed||0}/${v.branches.total||'待锁定'}</td><td>${v.branches.status||v.anchors.status||'等待'}</td></tr>`).join('');document.querySelector('#result').innerHTML=d.result?Object.entries(d.result).map(([arm,v])=>`<tr><td>${names[arm]}</td><td>${v.all.states}</td><td>${v.all.changed_machine}</td><td>${v.all.TTC_improved}</td><td>${v.all.joint_TTC_reward_improved}</td><td>${v.all.ratio_of_mean_TTC_change_pct.toFixed(3)}%</td></tr>`).join(''):'<tr><td colspan="6">全部配齐后汇总，所有负结果保留。</td></tr>';document.querySelector('#missing').textContent=d.missing_strata?.length?'缺失候选结构已记录：'+d.missing_strata.length+'组，无事后补样。':'';}catch(e){document.querySelector('#status').textContent='等待数据 '+e.message}}refresh();setInterval(refresh,5000);</script></html>'''


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            payload=json.dumps(data(),ensure_ascii=False).encode() if self.path.startswith('/data') else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8' if self.path.startswith('/data') else 'text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(payload)
        except (ConnectionAbortedError,ConnectionResetError,BrokenPipeError):pass
    def log_message(self,*args):pass


if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);url=f'http://127.0.0.1:{server.server_port}/';c.atomic(c.STAGE/'live.json',dict(url=url,pid=os.getpid()));print(url,flush=True);server.serve_forever()
