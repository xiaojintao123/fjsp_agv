"""Publish the completed read-only v30 diagnosis with provenance."""
from pathlib import Path
import machine_counterfactual_v30 as exp


def run():
    exp.verify()
    review=exp.read(exp.STAGE/'independent_review_20261117.json')
    signal=exp.read(exp.STAGE/'signal_decomposition.json')
    credit=exp.read(exp.STAGE/'actual_choice_credit_audit.json')
    exploration=exp.read(exp.STAGE/'exploration_audit.json')
    assert all(r['status'] in ('passed','complete') for r in (review,signal,credit,exploration))
    for file,r in [('review_machine_counterfactual_v30.py',review),('analyze_machine_signal_v30.py',signal),
                   ('audit_machine_choice_credit_v30.py',credit)]:assert exp.sha(exp.ROOT/file)==r.get('script_sha256',r.get('review_script_sha256'))
    assert exp.sha(exp.ROOT/'review_machine_counterfactual_v30.py')==exploration['script_sha256']
    text=exp.REPORT.read_text(encoding='utf8');mark='## 下一步选择'
    text=text[:text.index(mark)]
    g=credit['summary']
    text+='\n'.join(['## 真实更新中的动作与信用复核','',
        f'另读取三个seed各一次末期真实MUC机器更新的原始输入和已保存原版更新结果，共{g["total_rows"]}条缓存记录。只读模型副本，未重新执行优化器或仿真。实际采样权重的行为log概率可重放，掩码与动作可用性一致；单一可选机器的行占活跃机器行{g["forced_share_of_active_pct"]:.2f}%。保留这些行参与actor更新属于原本地实现，当前证据不将其判为错误。','',
        f'按固定等距索引抽768条非强制状态，用2048组共同高斯噪声比较整次原更新前后解码概率：贪心选择改变{g["whole_original_update_greedy_changes"]}/768，但{g["nonzero_probability_changes"]}/768的实际所选机器概率发生变化，平均绝对变化{g["mean_abs_actual_choice_probability_change"]*100:.3f}个百分点。实际优势加权的平均概率变化为{g["mean_advantage_weighted_probability_delta"]:.6f}。这是带Monte Carlo误差的描述统计，不是有效梯度或性能保证。更新并非完全没有作用；不能用贪心选择不变直接断言完全没有学习。','',
        '这768条训练状态与72条反事实验证状态不同，不能把验证状态的更好机器标签移植到训练缓存。单次优势也不是每个离散选择的真实优劣标签。','',
        '## 下一步选择','',
        '优化优先级保留在机器侧：本轮已证实局部存在同时改善TTC和完整奖励的选择，也观察到部分更好选择在固定sigma1下的概率较低，以及短期信用与长期TTC方向分歧。下一项应针对真实随机策略下的动作收益与优势方向，形成一个有依据的单因素候选；当前未确认需要立即修复的新实现冲突。','',
        '未自动启动三个新seed的300回合配对短训。论文公开状态、奖励、MS=1、sigma=1保持不变；不直接调gamma/lambda、放宽裁剪或添加反事实奖励。先确定候选及其论文依据，冻结实现和筛选规则，再按相同预算比较原版/候选；验证稳定改善后才正式重训。','',
        '本轮使用既有验证实例，72状态嵌套在36排程和3个训练seed中，不是72次独立训练；单点最优替代不是可部署策略，收益不能相加。正式模型及与Lei的差距保持原结论。','',
        '证据：`experiments/machine_counterfactual_20261117/`中的`results.json`、`independent_review_20261117.json`、`exploration_audit.json`、`signal_decomposition.json`、`actual_choice_credit_audit.json`。'])+'\n'
    exp.REPORT.write_text(text,encoding='utf8')
    names=['review_machine_counterfactual_v30.py','analyze_machine_signal_v30.py',
           'audit_machine_choice_credit_v30.py','finalize_machine_counterfactual_v30.py']
    sources={}
    for name in names:
        path=exp.STAGE/'analysis_source'/name;path.parent.mkdir(exist_ok=True)
        data=(exp.ROOT/name).read_bytes()
        if path.exists():assert path.read_bytes()==data
        else:path.write_bytes(data)
        sources[name]=exp.sha(path)
    evidence={name:exp.sha(exp.STAGE/name) for name in ('results.json','independent_review_20261117.json',
        'exploration_audit.json','signal_decomposition.json','actual_choice_credit_audit.json')}
    exp.write(exp.STAGE/'post_analysis_manifest.json',dict(sources=sources,evidence=evidence,report_sha256=exp.sha(exp.REPORT)))
    exp.write(exp.STAGE/'completion_audit.json',dict(status='passed',unique_branch_continuations=172,
        physical_branch_continuations=175,extra_technical_preflight_continuations=3,anchors=36,original_exact=72,
        model_and_source_hashes_verified=True,evidence=evidence,report=str(exp.REPORT),report_sha256=exp.sha(exp.REPORT),
        formal_model_changed=False,training_started=False,new_training_episodes=0,optimizer_steps=0))
    exp.verify()
    print('v30 complete:36 anchors,72 states,172 unique branches,175 physical continuations; no training')


if __name__=='__main__':run()
