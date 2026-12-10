"""Independent artifact checks and concise interpretation for the v21 report."""
import ast
import math
import statistics as stat
from pathlib import Path

import audit_candidate_learning_v21 as base

plan = base.verify()
stage = base.STAGE
rows = {(m, s): base.prior.read(stage / 'predictions' / f'{m}_{s}.json')['rows']
        for m in plan['methods'] for s in plan['seeds']}
snapshots = {r['snapshot_id']: r for m in plan['methods']
             for r in base.prior.read(stage / f'snapshots_{m}.json')['rows']}
for key, predictions in rows.items():
    assert len(predictions) == len(snapshots) == 960
    for row in predictions:
        snap = snapshots[row['snapshot_id']]
        probs = row['candidate_probability']
        assert len(probs) == len(snap['mask'])
        assert abs(sum(probs) - 1.) < 2e-6
        assert all(math.isfinite(p) and 0 <= p <= 1 for p in probs)
        assert all(p == 0. for p, mask in zip(probs, snap['mask']) if mask <= 0)
        assert snap['mask'][row['choice']] > 0
        if row['permutation_original_unique_top']:
            assert not row['permutation_physical_choice_changed']
result = base.prior.read(stage / 'results.json')
assert all(r['actor_parameter_gradient_norm'] > 0 for r in result['learning_path'])
assert all(r['maximum_behavior_logprob_error'] < 1e-4 for r in result['learning_path'])
bound = base.prior.read(stage / 'task_bound_results.json')
task_pairs = [(a, b) for s in plan['seeds'] for a, b in zip(rows[('A', s)], rows[('Lei', s)])
              if a['role'] == 'task' and a['valid_candidates'] > 1]
disagree = sum(a['choice'] != b['choice'] for a, b in task_pairs)
outside = bound['groups']['Lei']['choice_outside_bound_count']
assert disagree == 558 and outside == 49

def tree_nodes(path):
    return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(path.read_text(encoding='utf8')).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))}

main_path = base.ROOT / 'experiments/reference_optimization_20261103/source_v10/train_mappo.py'
lei_path = base.ROOT / 'experiments/paper_state_fix_20261030/source_v8/train_mappo.py'
a, b = tree_nodes(main_path), tree_nodes(lei_path)
static = dict(ast_equal={name: a[name] == b[name] for name in ('compute_gae', 'compute_reward', 'PopArtNormalizer')},
              main_source=str(main_path), Lei_source=str(lei_path),
              main_source_sha256=base.prior.sha(main_path), Lei_source_sha256=base.prior.sha(lei_path),
              known_other_training_differences=['A machine active-only advantage normalization; Lei all-transition normalization',
                                               'A machine orthogonal initialization and Adam eps1e-5; Lei CandidateActor defaults'],
              interpretation='These are additional local implementation differences, not confirmed paper conflicts or causal effects.')
base.write(stage / 'static_learning_contract.json', static)
by_seed = []
for (method, seed), rr in rows.items():
    for role in base.ROLES:
        active = [r for r in rr if r['role'] == role and r['valid_candidates'] > 1]
        by_seed.append(dict(method=method, seed=seed, role=role, n=len(active),
                            entropy=stat.mean(r['normalized_candidate_entropy'] for r in active),
                            top_probability=stat.mean(r['deterministic_choice_probability'] for r in active)))
base.write(stage / 'independent_checks.json', dict(status='passed', valid_probabilities=True,
           invalid_candidate_probability_zero=True, unique_top_permutation_invariance=True,
           all_actor_gradient_norms_positive=True, task_choice_disagreements=disagree,
           disagreements_outside_necessary_TS5_bound=outside,
           outside_bound_fraction_of_disagreements=outside / disagree,
           per_training_seed=by_seed, static_learning_contract=static,
           finalizer_sha256=base.prior.sha(__file__)))

target = Path(base.prior.read(stage / 'completion_audit.json')['report'])
text = target.read_text(encoding='utf8')
marker = '## 本轮最明确的新发现'
if marker not in text:
    summary = '''
## 本轮最明确的新发现

1. 同源候选字段进入学习的方式不同。主方法通过高斯权重的log概率更新；Lei直接通过候选分类概率更新其非线性编码器。12组缓存检查均能复现行为log概率，主方法actor梯度均非零；没有发现“主方法完全不学习”的证据。
2. 任务侧的候选分布差别显著：同一批状态上，主方法确定性首选的采样概率为95.50%，Lei为49.93%；三个训练seed同向。归一化候选熵分别0.0309与0.4740。机器侧相反，Lei候选熵更低，因此不能笼统归因为主方法所有角色探索不足。这些是在已训练模型上的测量，不是完整训练历史。
3. TS=5确实限制任务选择：每状态平均只有21.94%的候选留在必要允许带内。但1413次非强制配对前向的558次选择分歧中，仅49次（8.78%）涉及Lei选择落在带外，其余509次仍在带内。故“硬约束差异”不足以单独解释全部选择分歧，更不能解释完整TTC差距。
4. 人工交换BEWT候选列使主方法12.31%的选择变化、Lei59.45%；交换SEAT列则双方均约96%。这是任务拖期信息利用差异的线索，人工干预可能破坏物理一致性，不可当作特征的TTC因果贡献。

下一步优先核对任务侧SEAT/EATP是否准确表达论文的取料就绪语义，以及拖期信息在固定调整后的有效作用；保持公开的TS=5、MS=1、AS=5、σ=1，不因这些诊断直接改变主方法或重训。候选编码、高层释放、critic信息、初始化和优势标准化同时存在差别，本轮没有将它们的性能贡献分离。

'''
    text = text.replace('## 同一批物理状态怎样比较', summary + '## 同一批物理状态怎样比较', 1)
text = text.replace('这项指标在读取模型预测结果前单独登记，使用全部快照与全部冻结模型。',
                    '这项补充指标在主预测文件已生成、分析者尚未读取预测数值时单独登记，作为探索性数学诊断；并非整个实验前预登记。登记时文件列表保存在task_bound_plan.json。使用全部快照与全部冻结模型。')
if '## 其他训练实现差别与可复核性' not in text:
    text += '''
## 其他训练实现差别与可复核性

参考A机器分支采用有效机器优势标准化、正交初始化及Adam eps=1e-5；本地Lei采用其冻结CandidateActor默认初始化及旧版全转移优势标准化。这些已登记的本地设置也可能影响学习，不能把双方性能差异全归于候选编码。它们没有在本轮被更改，当前也不是已确认的作者实现冲突。

static_learning_contract.json记录了原始GAE、奖励与PopArt函数的AST比较；independent_checks.json记录逐快照概率、有效候选、列置换、actor梯度与逐seed结果。分析脚本为audit_candidate_learning_v21.py、analyze_candidate_constraints_v21.py、finalize_candidate_audit_v21.py。
'''
target.write_text(text, encoding='utf8')
audit = base.prior.read(stage / 'completion_audit.json')
audit.update(report_sha256=base.prior.sha(target), independent_artifact_checks='passed',
             finalizer_sha256=base.prior.sha(__file__))
base.write(stage / 'completion_audit.json', audit)
base.verify()
print('v21 independent probability/gradient/source checks passed; report finalized', flush=True)
