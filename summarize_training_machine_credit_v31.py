"""Publish a bounded interpretation of the independently reviewed v31 pilot."""
from pathlib import Path
import training_machine_credit_v31 as exp


def run():
    exp.verify();review=exp.read(exp.STAGE/'independent_review_20261117.json');assert review['status']=='passed'
    result=exp.read(exp.STAGE/'results.json');assert exp.sha(exp.STAGE/'results.json')==review['result_sha256']
    pairs=[(s,d) for s in result['states'] for d in s['comparisons'] if d['pilot_consistent_improvement']]
    assert len(pairs)==3
    block=['## 本轮判断','',
        '真实随机策略下的续跑没有支持“机器更新普遍朝错误方向走”：达到预登记小样本改善模式的3个替代中，整次原更新后没有一个估计概率下降，2个上升、1个在8192次共同噪声估计下未见变化。不能将上一轮确定性验证中的GAE分歧，直接推广为真实训练中的普遍错误。','',
        '同时保留两个局部线索：一个改善替代原本极少被选；部分改善替代的平均续跑GAE仍较低。仅4条后续随机流不能确认它们的条件动作价值，更不能据此改公开gamma/lambda或给训练增加反事实奖励。','',
        '|seed/状态|替代机器|4流平均TTC变化|同时改善流数|估计选择概率前→后|','|---|---:|---:|---:|---|']
    for s,d in pairs:
        block.append(f'|{s["seed"]}/{s["state_index"]}|{d["machine_id"]}|{d["mean_ttc_change_pct"]:+.2f}%|{d["paired_joint_wins"]}/4|{d["probability_before"]:.3%}→{d["probability_after"]:.3%}|')
    block+=['','优化方向进一步收窄为：核实低概率改善候选在更多真实训练状态中的覆盖，并检验有限轨迹下优势方向的稳定性。当前结果不足以选定有把握的单因素修复；不重复宣称已定位代码错误，不自动追加训练。正式主方法与Lei的差距尚未缩小。','']
    text=exp.REPORT.read_text(encoding='utf8');marker='## 解释范围'
    if '## 本轮判断' not in text:text=text.replace(marker,'\n'.join(block)+'\n'+marker)
    exp.REPORT.write_text(text,encoding='utf8')
    names=['review_training_machine_credit_v31.py','summarize_training_machine_credit_v31.py']
    source={}
    for name in names:
        path=exp.STAGE/'analysis_source'/name;path.parent.mkdir(exist_ok=True)
        payload=(exp.ROOT/name).read_bytes()
        if path.exists():assert path.read_bytes()==payload
        else:path.write_bytes(payload)
        source[name]=exp.sha(path)
    audit=exp.read(exp.STAGE/'completion_audit.json');audit['report_sha256']=exp.sha(exp.REPORT)
    audit['analysis_source']=source;exp.write(exp.STAGE/'completion_audit.json',audit)
    print('v31 reviewed and complete; no training or optimizer steps')


if __name__=='__main__':run()
