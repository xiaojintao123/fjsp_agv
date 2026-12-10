"""Full neutral-migration/action/cache preflight; never trains a policy."""
import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import shutil
import struct
import traceback

from .atomic_io import atomic_json
from .paired_common import digest, fingerprint
from .runner import torch_runtime
from .order_environment import OrderDeliveryEnv, WAIT
from .masked_delivery import sample_masked
from .audit_task_information import schedule_result
from .work_features import WORK_SCHEMA
from .task_work_policy import migrate_legacy
from .task_work_cache import sample_task_work, replay_task_work, TaskWorkDecision


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def verify(root):
    root = Path(root); p = read(root/'plan.json')
    if digest(root/'plan.json') != (root/'plan.sha256').read_text().strip():
        raise ValueError('Adapter check plan changed')
    for path, wanted in p['protected_artifacts'].items():
        if digest(path) != wanted:
            raise ValueError('Protected artifact changed: '+path)
    for name, wanted in read(root/'source_manifest.json').items():
        if digest(root/'source'/'factory_worker'/name) != wanted:
            raise ValueError('Frozen adapter source changed: '+name)
    return p


def prepare(parent, root):
    parent = Path(parent).resolve(); root = Path(root).resolve()
    if root.exists(): raise ValueError('Use a new output directory')
    prior = read(parent/'plan.json')
    if not read(parent/'complete.json')['policy_rollouts'] == 480:
        raise ValueError('Expected completed pressure diagnostic')
    protected = dict(prior['protected_artifacts'])
    protected[str(parent/'plan.json')] = digest(parent/'plan.json')
    for name, wanted in read(parent/'source_manifest.json').items():
        path = parent/'source'/'factory_worker'/name
        if digest(path) != wanted: raise ValueError('Parent source changed')
        protected[str(path)] = wanted
    for name, wanted in read(parent/'dataset_manifest.json').items():
        protected[str(parent/'datasets'/name)] = wanted
    cases = []
    for c in prior['cases']:
        path = parent/'datasets'/f"case_{c['scenario']}_{c['data_seed']}.json"
        cases.append({**c, 'path': str(path), 'sha256': digest(path)})
        for m in prior['models']:
            ref = parent/'results'/f"s{m['seed']}_e{m['step']}_d{c['data_seed']}_frozen.json"
            protected[str(ref)] = digest(ref)
    plan = {'date': '2026-11-24', 'parent': str(parent), 'models': prior['models'], 'cases': cases,
            'protected_artifacts': protected, 'schema': WORK_SCHEMA,
            'feature': 'Unstarted nominal work + observed nominal residual of running units, divided by fixed day_minutes; one task-only input; no clipping or running normalization',
            'migration': 'Preserve old task first matmul42 and add zero64x1 work projection before its tanh; old crew54 and critic22 unchanged',
            'budget': {'neutral_full_rollouts': 96, 'models': 6, 'cases': 16, 'new_training_episodes': 0, 'optimizer_steps': 0},
            'required': ['Every deterministic task/crew and final schedule hash/score/return must equal the previous frozen result',
                         'Every100decisions compare stochastic old/new action, role logs and post-sample RNG; restore RNG afterwards',
                         'Every cached decision replays task/crew/joint probability with3e-6 tolerance; padded batches128',
                         'Nonzero fixture work weights=.1, sampled every100decisions without execution, must replay and leave conditional worker logits unchanged',
                         'One legal old-input alias with different work per checkpoint must have a finite nonzero gradient for the new work column; no optimizer step',
                         'All old task/worker/critic and formal checkpoint hashes unchanged; six untrained candidates saved separately with optimizer_migrated=false'],
            'limitations': 'Technical compatibility/learnability-path checks only. Zero migration deliberately preserves TTC; no training efficacy claim. A trained update/optimizer migration is not implemented by this preflight',
    }
    root.mkdir(parents=True); shutil.copytree(parent/'source'/'factory_worker', root/'source'/'factory_worker')
    for name in ('work_features.py', 'task_work_policy.py', 'task_work_cache.py',
                 'audit_task_work_adapter.py', 'test_task_work_policy.py'):
        shutil.copy2(Path(__file__).parent/name, root/'source'/'factory_worker'/name)
    atomic_json(root/'plan.json', plan); (root/'plan.sha256').write_text(digest(root/'plan.json'), encoding='utf-8')
    atomic_json(root/'source_manifest.json', {p.name: digest(p) for p in sorted((root/'source'/'factory_worker').glob('*.py'))})
    project = Path(prior['base_bundle']).resolve().parents[3]
    (root/'source'/'launch.py').write_text('import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent))\nsys.path.insert(1,'+repr(str(project/'_pylib'))+')\nfrom factory_worker.audit_task_work_adapter import main\nmain()\n', encoding='utf-8')
    for name in ('results', 'parts', 'candidates', 'caches', 'traces'):
        (root/name).mkdir()
    atomic_json(root/'status.json', {'phase': 'ready', 'new_training_episodes': 0, 'optimizer_steps': 0})
    verify(root)
    print(json.dumps({'root': str(root), 'budget': plan['budget']}))


def compare_decisions(a, b):
    for name in ('task_id', 'worker_ids', 'task_mask', 'task_ids', 'crew_ids', 'task_features',
                 'crew_features', 'global_state', 'old_value', 'old_log_probability',
                 'old_task_log_probability', 'old_crew_log_probability'):
        if getattr(a, name) != getattr(b, name):
            raise RuntimeError('Neutral migration changed '+name)


def gradient_certificate(model, d):
    import torch
    groups = defaultdict(list)
    for i, (f, allowed) in enumerate(zip(d.task_features, d.task_mask)):
        if allowed: groups[struct.pack('<20f', *f)].append(i)
    pair = None
    for indexes in groups.values():
        for a in indexes:
            for b in indexes:
                if d.task_work_minutes[b] > d.task_work_minutes[a]+1e-8:
                    pair = a, b; break
            if pair: break
        if pair: break
    if not pair: return None
    a, b = pair
    x = torch.tensor([t+d.global_state for t in d.task_features], dtype=torch.float32)
    e = torch.tensor(d.task_extra_features, dtype=torch.float32)
    scores = model.task_actor(x, e).flatten()
    difference = scores[b]-scores[a]
    grad = torch.autograd.grad(difference, model.task_actor.work_weight)[0]
    norm = float(grad.norm())
    if not bool(torch.isfinite(grad).all()) or norm <= 0 or float(difference.detach()) != 0:
        raise RuntimeError('Work-column gradient reachability check failed')
    return {'tasks': [d.task_ids[a], d.task_ids[b]], 'old_features_identical': True,
            'raw_work_minutes': [d.task_work_minutes[a], d.task_work_minutes[b]],
            'initial_score_difference': 0., 'new_column_gradient_norm': norm,
            'optimizer_steps': 0}


def write_caches(path, rows):
    with gzip.open(path, 'wt', encoding='utf-8', compresslevel=3) as f:
        for d in rows: f.write(json.dumps(asdict(d), ensure_ascii=False)+'\n')


def run(root, index):
    root = Path(root); p = verify(root); torch = torch_runtime()
    from .policy import WorkerCooperativePolicy
    spec = p['models'][index]
    with torch.random.fork_rng(devices=[]):
        old = WorkerCooperativePolicy(20, 12, 22)
        old.load_state_dict(torch.load(spec['path'], map_location='cpu', weights_only=False)['state_dict'])
    old.eval(); new = migrate_legacy(old); new.eval()
    old_before = fingerprint(old.state_dict()); new_before = fingerprint(new.state_dict())
    for a, b in ((old.task_actor, new.task_actor.base), (old.worker_actor, new.worker_actor), (old.critic, new.critic)):
        if fingerprint(a.state_dict()) != fingerprint(b.state_dict()): raise ValueError('Role migration changed a weight')
    probe = deepcopy(new)
    with torch.no_grad(): probe.task_actor.work_weight.fill_(.1)
    probe_before = fingerprint(probe.state_dict())
    path = root/'candidates'/f"seed_{spec['seed']}_source{spec['step']}_untrained.pt"
    torch.save({'schema': WORK_SCHEMA, 'state_dict': new.state_dict(), 'source_checkpoint': spec,
                'adapter_training_episodes': 0, 'optimizer_migrated': False, 'optimizer': None}, path)
    reloaded = migrate_legacy(old); reloaded.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['state_dict']); reloaded.eval()
    if fingerprint(reloaded.state_dict()) != new_before: raise ValueError('Checkpoint roundtrip changed parameters')
    stochastic = 0; alias_certificate = None; all_errors = []; probe_errors = []; decisions_total = 0
    for case_index, case_spec in enumerate(p['cases']):
        uid = f"s{spec['seed']}_e{spec['step']}_d{case_spec['data_seed']}"
        atomic_json(root/f'worker_{index}_status.json', {'phase': 'neutral_action_replay', 'seed': spec['seed'], 'step': spec['step'],
                    'case': case_spec['data_seed'], 'completed': case_index, 'total': 16, 'new_training_episodes': 0})
        case = read(case_spec['path']); env = OrderDeliveryEnv(case['instance'], case['orders'])
        caches = []; probe_caches = []; actions = []; local_stochastic = 0
        while not env.done:
            env.advance()
            if env.done: break
            a = sample_masked(old, env, True, 'guided_gate'); b = sample_task_work(new, env, True)
            compare_decisions(a, b)
            if b.task_id == WAIT: raise ValueError('Forbidden voluntary WAIT')
            if len(caches) % 100 == 0:
                rng = torch.get_rng_state().clone()
                physical = (env.t, len(env.records), env.serial, len(env.events))
                sample_a = sample_masked(old, env, False, 'guided_gate'); after = torch.get_rng_state().clone()
                torch.set_rng_state(rng); sample_b = sample_task_work(new, env, False)
                compare_decisions(sample_a, sample_b)
                if not torch.equal(after, torch.get_rng_state()): raise ValueError('Sampling RNG drift')
                torch.set_rng_state(rng)
                probe_caches.append(sample_task_work(probe, env, False)); torch.set_rng_state(rng)
                if physical != (env.t, len(env.records), env.serial, len(env.events)):
                    raise ValueError('Sampling mutated physical state')
                g = torch.tensor(b.global_state); t = torch.tensor(b.task_features); c = torch.tensor(b.crew_features); e = torch.tensor(b.task_extra_features)
                with torch.no_grad():
                    _, crew_a = new._distributions(g, t, c, b.task_index, b.task_mask, task_extra=e)
                    _, crew_b = probe._distributions(g, t, c, b.task_index, b.task_mask, task_extra=e)
                    if not torch.equal(crew_a.logits, crew_b.logits): raise ValueError('Work feature leaked into conditional worker')
                    roundtrip_lp = float(reloaded.evaluate(b)[0])
                    if abs(roundtrip_lp-b.old_log_probability) > 3e-6: raise ValueError('Checkpoint cache replay drift')
                local_stochastic += 1
            if alias_certificate is None:
                alias_certificate = gradient_certificate(new, b)
            caches.append(b); actions.append({'time': env.t, 'task': b.task_id, 'crew': list(b.worker_ids),
                                             'task_logp': b.old_task_log_probability, 'crew_logp': b.old_crew_log_probability})
            env.start(b.task_id, b.worker_ids)
            if len(caches) > 50000: raise ValueError('Decision limit')
        result = schedule_result(env, case)
        ref = read(Path(p['parent'])/'results'/f"s{spec['seed']}_e{spec['step']}_d{case_spec['data_seed']}_frozen.json")
        for name in ('delivery', 'return', 'schedule_sha256'):
            if result[name] != ref[name]: raise ValueError('Neutral full-rollout mismatch: '+name)
        stats = replay_task_work(new, caches); probe_stats = replay_task_work(probe, probe_caches)
        all_errors.append(stats); probe_errors.append(probe_stats); stochastic += local_stochastic; decisions_total += len(caches)
        write_caches(root/'caches'/f'{uid}_neutral.jsonl.gz', caches)
        write_caches(root/'caches'/f'{uid}_activated_not_executed.jsonl.gz', probe_caches)
        with gzip.open(root/'caches'/f'{uid}_neutral.jsonl.gz', 'rt', encoding='utf-8') as f:
            d = TaskWorkDecision(**json.loads(next(f)))
        replay_task_work(new, [d])
        with gzip.open(root/'traces'/f'{uid}_actions.jsonl.gz', 'wt', encoding='utf-8', compresslevel=3) as f:
            for action in actions: f.write(json.dumps(action)+'\n')
        atomic_json(root/'results'/f'{uid}.json', {**case_spec, 'seed': spec['seed'], 'step': spec['step'],
                    'deterministic_decisions_checked': len(caches), 'stochastic_states_checked': local_stochastic,
                    'schedule_reproduced': True, 'replay': stats, 'activated_fixture_replay': probe_stats, **result})
        print(json.dumps({'model': index, 'case': case_spec['data_seed'], 'completed': case_index+1, 'decisions': len(caches),
                          'replay_error': stats['joint_probability_replay_error']}), flush=True)
    if alias_certificate is None: raise ValueError('No gradient reachability certificate')
    if fingerprint(old.state_dict()) != old_before or fingerprint(new.state_dict()) != new_before or fingerprint(probe.state_dict()) != probe_before:
        raise ValueError('Audit modified parameters')
    verify(root)
    atomic_json(root/'parts'/f'model_{index}.json', {'rollouts': 16, 'decisions': decisions_total,
                'stochastic_states': stochastic, 'gradient_certificate': alias_certificate,
                'max_joint_replay_error': max(s['joint_probability_replay_error'] for s in all_errors),
                'max_activated_joint_replay_error': max(s['joint_probability_replay_error'] for s in probe_errors),
                'model_parameters_unchanged': True, 'new_training_episodes': 0, 'optimizer_steps': 0})
    atomic_json(root/f'worker_{index}_status.json', {'phase': 'complete', 'completed': 16, 'new_training_episodes': 0})


def analyze(root):
    root = Path(root); p = verify(root)
    parts = [read(root/'parts'/f'model_{i}.json') for i in range(6)]
    rows = [read(f) for f in (root/'results').glob('*.json')]
    expected = {(m['seed'], m['step'], c['data_seed']) for m in p['models'] for c in p['cases']}
    actual = {(r['seed'], r['step'], r['data_seed']) for r in rows}
    if len(rows) != 96 or actual != expected: raise ValueError('Coverage incomplete')
    complete = {'neutral_rollouts': 96, 'deterministic_decisions': sum(x['decisions'] for x in parts),
                'stochastic_states': sum(x['stochastic_states'] for x in parts), 'gradient_certificates': 6,
                'max_joint_replay_error': max(x['max_joint_replay_error'] for x in parts),
                'max_activated_joint_replay_error': max(x['max_activated_joint_replay_error'] for x in parts),
                'all_schedules_reproduced': all(r['schedule_reproduced'] for r in rows),
                'all_resources_valid': all(r['resource_valid'] for r in rows),
                'formal_models_unchanged': True, 'worker_input_dim': 54, 'critic_input_dim': 22,
                'new_task_only_parameters': 64, 'untrained_candidates_saved': 6,
                'new_training_episodes': 0, 'optimizer_steps': 0, 'optimizer_state_migrated': False,
                'technical_gate_passed': True, 'TTC_improvement_verified': False}
    atomic_json(root/'complete.json', complete)
    atomic_json(root/'next_step_decision.json', {'technical_gate_passed': True, 'new_training_started': False,
                'formal_models_changed': False, 'worker_actor_retained': True, 'performance_unchanged_by_design': True,
                'ready_for': 'Design dedicated cached-batch update/optimizer migration before any paired learning test',
                'not_verified': 'Whether the new input is learned effectively or reduces N01 tardiness'})
    text = ['# 任务头绝对剩余工作量输入：动作与概率回放核验', '',
            '技术核验通过。任务头新增一个按工作日分钟换算的绝对剩余工作量输入，不截断、不按批次归一化。工人头继续使用原12+20+22维输入，critic仍为22维。', '',
            '新增64个任务侧参数初始化为零；保留原任务第一层42维矩阵运算，再平行加入新特征投影，因此旧策略和原浮点并列处理可复现。原模型、工人输入与参数不变，未训练。', '',
            f"六个既有检查点×16个压力实例，共96条完整排程全部复现旧排程hash、交付分数及回报。逐决策核对{complete['deterministic_decisions']}个确定性任务/工人动作；另在{complete['stochastic_states']}个状态验证随机动作、分角色概率和随机数状态一致。", '',
            f"全部缓存用变长填充批次回放，最大联合log概率误差{complete['max_joint_replay_error']:.9g}（门槛3e-6）。非零连接测试fixture只采样、不执行排程，最大回放误差{complete['max_activated_joint_replay_error']:.9g}；其条件工人概率保持原样。", '',
            '## 新输入确实可接收学习信号', '',
            '|seed/来源端点|原输入相同的任务|绝对工作量/分钟|新增连接梯度范数|', '|---|---|---|---:|']
    for spec, part in zip(p['models'], parts):
        c = part['gradient_certificate']
        text.append(f"|{spec['seed']}/{spec['step']}|{'，'.join(c['tasks'])}|{c['raw_work_minutes']}|{c['new_column_gradient_norm']:.9g}|")
    text += ['', '六个模型均存在原任务输入相同、绝对工作量不同的候选；新增连接的梯度有限且非零。只计算梯度，不执行优化器step。它证明信息可进入任务排序的学习通路，不能证明PPO将学得有效选择。', '',
             '## 缓存与兼容性', '',
             '- 每个决策分别保存原任务特征、任务专用新特征、原工人特征、候选身份与掩码、分角色及联合概率、固定换算尺度。',
             '- 回放只读取缓存，不读取变化后的环境；非零测试覆盖防止零初始化掩盖漏接输入。掩码、尺度或抵消的分角色概率错误会被拒绝。',
             '- 原训练入口会明确拒绝缺失新增特征的调用，不会悄悄丢掉新输入。正式旧入口及冻结源码未修改。',
             '- 六个候选保存在candidates，均为未训练的技术候选；原优化器状态未迁移，当前没有自动接入正式训练。', '',
             '## 结论边界与下一步', '',
             '本轮零初始化有意保持原动作与TTC，N01的既有延期没有因此解决。上一阶段94.35%的TTC下降来自规则探针，不能算作这六个未训练候选的收益。',
             '下一步需要先设计专用批量更新及优化器状态迁移，确认仍为同预算、同初始化的单因素比较，再决定配对学习验证。当前新增训练回合0、优化器更新0，所有正式模型保留。', '']
    (root/'任务工作量输入与回放核验.md').write_text('\n'.join(text), encoding='utf-8')
    atomic_json(root/'status.json', {'phase': 'complete', **complete})
    print(json.dumps(complete))


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('prepare'); q.add_argument('parent'); q.add_argument('root')
    q = sub.add_parser('run'); q.add_argument('root'); q.add_argument('--model-index', type=int, choices=range(6), required=True)
    q = sub.add_parser('analyze'); q.add_argument('root'); a = p.parse_args()
    if a.command == 'prepare': prepare(a.parent, a.root)
    else:
        try:
            if a.command == 'run': run(a.root, a.model_index)
            else: analyze(a.root)
        except Exception:
            (Path(a.root)/f"failure_{getattr(a, 'model_index', a.command)}.txt").write_text(traceback.format_exc(), encoding='utf-8')
            raise


if __name__ == '__main__': main()
