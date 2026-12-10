"""Named optimizer migration and disposable first-update compatibility tests.

Only previously persisted trajectories are replayed. The30 explicitly counted
optimizer steps run on disposable numerical fixtures, never the warm starts.
No updated fixture is evaluated for scheduling performance or promoted.
"""
import argparse
from copy import deepcopy
import gzip
import json
from pathlib import Path
import shutil
import traceback

from .atomic_io import atomic_json
from .paired_common import digest, fingerprint, save_checkpoint
from .runner import torch_runtime
from .task_work_optimizer import (LEGACY_ORDER, restore_legacy_adam, migrate_adam,
    optimizer_by_name, mapped_name, make_task_work_checkpoint, load_task_work_checkpoint)
from .task_work_policy import migrate_legacy
from .task_work_cache import TaskWorkDecision, pack_task_work, replay_task_work_batch
from .task_work_update import advantages_and_targets, _apply_minibatch
from .delivery_learning import update_joint, delivery_return
from .delivery_objective import score_deliveries
from .order_environment import OrderDeliveryEnv
from .audit_task_information import schedule_result
from .work_features import work_snapshot


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def verify(root):
    root = Path(root)
    if digest(root/'plan.json') != (root/'plan.sha256').read_text().strip(): raise ValueError('Technical test plan changed')
    plan = read(root/'plan.json')
    for path, wanted in plan['protected_artifacts'].items():
        if digest(path) != wanted: raise ValueError('Protected artifact changed: '+path)
    for name, wanted in read(root/'source_manifest.json').items():
        if digest(root/'source'/'factory_worker'/name) != wanted: raise ValueError('Frozen update source changed: '+name)
    return plan


def prepare(parent, root):
    parent = Path(parent).resolve(); root = Path(root).resolve()
    if root.exists(): raise ValueError('Use a new technical test directory')
    old = read(parent/'plan.json'); protected = dict(old['protected_artifacts'])
    if not read(parent/'complete.json')['technical_gate_passed']: raise ValueError('Adapter preflight not passed')
    for name, wanted in read(parent/'source_manifest.json').items():
        path = parent/'source'/'factory_worker'/name
        if digest(path) != wanted: raise ValueError('Previous source changed')
        protected[str(path)] = wanted
    for name, wanted in read(parent/'candidate_manifest.json').items(): protected[str(parent/'candidates'/name)] = wanted
    case = next(c for c in old['cases'] if c['data_seed'] == 39000)
    jobs = []
    for m in old['models']:
        uid = f"s{m['seed']}_e{m['step']}_d39000"
        cache = parent/'caches'/f'{uid}_neutral.jsonl.gz'; ref = parent/'results'/f'{uid}.json'
        protected[str(cache)] = digest(cache); protected[str(ref)] = digest(ref)
        jobs.append({**m, 'cache': str(cache), 'reference': str(ref)})
    plan = {'date': '2026-11-24', 'parent': str(parent), 'case': case, 'jobs': jobs,
            'protected_artifacts': protected,
            'legacy_name_evidence': 'Frozen policy.py registers task/worker/critic Sequential0/2/4; frozen paired_common.py creates Adam(model.parameters()); only certified18-name source layout and positional IDs0..17 accepted',
            'migration': 'Copy every old parameter state by name; task_actor.X maps to task_actor.base.X; worker/critic names unchanged; extra64x1 work tensor in separate group with same hyperparameters and lazy counter0',
            'PPO_unchanged': {'gamma': 1., 'lambda': .95, 'clip': .2, 'entropy': .01, 'value_coefficient': .5, 'gradient_clip': .5, 'default_epochs': 4, 'minibatch': 128},
            'fixtures': 'Per checkpoint: one original first minibatch, one frozen-column new control, one active-column first minibatch, and identical second minibatches before/after checkpoint reload =5disposable Adam steps',
            'data_scope': 'One previously generated deterministic inference trajectory per checkpoint, reconstructed from persisted decisions only; not on-policy training data, no performance inference from these fixture updates',
            'budget': {'existing_trajectory_replays': 6, 'technical_fixture_optimizer_steps': 30,
                       'new_factory_policy_rollouts': 0, 'formal_training_episodes': 0, 'formal_optimizer_steps': 0},
            'required': ['Old moments/counters/hyperparameters exact at migration', 'Frozen-column first update and optimizer state bitwise identical to original',
                         'Active work column updates finitely with first counter1', 'Checkpoint continuation bitwise identical',
                         'Six pristine migrated warm starts unchanged by fixtures; all formal checkpoint/input hashes unchanged'],
            'limitations': 'These tests verify update/migration correctness only, not N01 or TTC improvement. No paired short-training runner is launched',
    }
    root.mkdir(parents=True); shutil.copytree(parent/'source'/'factory_worker', root/'source'/'factory_worker')
    for name in ('task_work_cache.py', 'task_work_optimizer.py', 'task_work_update.py', 'test_task_work_update.py', 'audit_task_work_update.py'):
        shutil.copy2(Path(__file__).parent/name, root/'source'/'factory_worker'/name)
    atomic_json(root/'plan.json', plan); (root/'plan.sha256').write_text(digest(root/'plan.json'), encoding='utf-8')
    atomic_json(root/'source_manifest.json', {p.name: digest(p) for p in sorted((root/'source'/'factory_worker').glob('*.py'))})
    # The parent's launcher already has the verified project _pylib path.
    launch = (parent/'source'/'launch.py').read_text(encoding='utf-8').replace('factory_worker.audit_task_work_adapter', 'factory_worker.audit_task_work_update')
    (root/'source'/'launch.py').write_text(launch, encoding='utf-8')
    for name in ('warm_starts', 'technical_fixtures', 'results'): (root/name).mkdir()
    atomic_json(root/'status.json', {'phase': 'ready', 'formal_training_episodes': 0, 'formal_optimizer_steps': 0})
    verify(root); print(json.dumps({'root': str(root), 'budget': plan['budget']}))


class _OneStepDone(Exception): pass


class _OneStepOptimizer:
    def __init__(self, optimizer): self.inner = optimizer; self.steps = 0
    def __getattr__(self, name): return getattr(self.inner, name)
    def step(self):
        self.inner.step(); self.steps += 1
        raise _OneStepDone()


def shared_difference(legacy, model):
    import torch
    other = dict(model.named_parameters()); delta = 0.; exact = True
    for name, p in legacy.named_parameters():
        q = other[mapped_name(name)]; delta = max(delta, float((p-q).detach().abs().max()))
        exact = exact and torch.equal(p, q)
    return exact, delta


def reconstruct(plan, job):
    from .masked_delivery import eligibility
    with gzip.open(job['cache'], 'rt', encoding='utf-8') as f:
        ds = [TaskWorkDecision(**json.loads(line)) for line in f]
    case = read(plan['case']['path']); env = OrderDeliveryEnv(case['instance'], case['orders'])
    rewards = []; previous = 0.
    for d in ds:
        env.advance()
        ids = tuple(env.action_ids())
        if tuple(d.task_ids) != ids or tuple(d.task_mask) != eligibility(env, ids, 'guided_gate'):
            raise ValueError('Persisted decision support did not reconstruct')
        if d.global_state != env.global_features() or d.task_features != env.task_features(ids):
            raise ValueError('Persisted state features did not reconstruct')
        raw, extra, scale = work_snapshot(env, ids)
        if (raw, extra, scale) != (d.task_work_minutes, d.task_extra_features, d.work_scale_minutes):
            raise ValueError('Persisted absolute work did not reconstruct')
        env.start(d.task_id, d.worker_ids); env.advance()
        score = score_deliveries(case['orders'], env.receipts, env.t)
        value = delivery_return(score, env.horizon); rewards.append(value-previous); previous = value
    result = schedule_result(env, case); expected = read(job['reference'])
    for key in ('delivery', 'return', 'schedule_sha256'):
        if result[key] != expected[key]: raise ValueError('Reconstructed existing trajectory differs')
    if abs(sum(rewards)-result['return']) > 1e-6: raise ValueError('Reconstructed rewards do not telescope')
    return ds, rewards


def run(root):
    root = Path(root); plan = verify(root); torch = torch_runtime()
    from .policy import WorkerCooperativePolicy
    results = []
    for index, job in enumerate(plan['jobs']):
        atomic_json(root/'status.json', {'phase': 'optimizer_and_update_fixture', 'completed': index, 'total': 6,
                    'seed': job['seed'], 'source_step': job['step'], 'formal_training_episodes': 0})
        checkpoint = torch.load(job['path'], map_location='cpu', weights_only=False)
        with torch.random.fork_rng(devices=[]):
            old = WorkerCooperativePolicy(20, 12, 22); old.load_state_dict(checkpoint['state_dict'])
        old.eval(); oldopt = restore_legacy_adam(old, checkpoint, certified_order=LEGACY_ORDER)
        old_before = (fingerprint(old.state_dict()), fingerprint(oldopt.state_dict()))
        if fingerprint(oldopt.state_dict()) != fingerprint(checkpoint['optimizer']): raise ValueError('Legacy restoration changed optimizer state')
        warm = migrate_legacy(old); warmopt = migrate_adam(old, oldopt, warm)
        warm_before = (fingerprint(warm.state_dict()), fingerprint(warmopt.state_dict()))
        old_named = optimizer_by_name(old, oldopt); new_named = optimizer_by_name(warm, warmopt)
        for name, state in old_named['state'].items():
            if fingerprint(state) != fingerprint(new_named['state'][mapped_name(name)]): raise ValueError('Inherited state changed')
        if new_named['state']['task_actor.work_weight']: raise ValueError('New column did not start cold')
        payload = make_task_work_checkpoint(warm, warmopt, source=job,
                    torch_rng=checkpoint['torch_rng'], python_rng=checkpoint['python_rng'])
        target = root/'warm_starts'/f"seed_{job['seed']}_source{job['step']}_untrained.pt"
        save_checkpoint(target, payload)
        restored, restoredopt = load_task_work_checkpoint(torch.load(target, map_location='cpu', weights_only=False))
        if (fingerprint(restored.state_dict()), fingerprint(restoredopt.state_dict())) != warm_before:
            raise ValueError('Warm checkpoint roundtrip changed state')
        ds, rewards = reconstruct(plan, job); batch = pack_task_work(ds)
        replay = replay_task_work_batch(warm, batch); advantages, targets = advantages_and_targets(batch, rewards)
        # Controls are independent objects; neither old nor warm is updated.
        baseline = deepcopy(old); baseopt = restore_legacy_adam(baseline, checkpoint, certified_order=LEGACY_ORDER)
        neutral = migrate_legacy(old); neutralopt = migrate_adam(old, oldopt, neutral)
        neutral.task_actor.work_weight.requires_grad_(False)
        torch.manual_seed(20261124+index); rng = torch.get_rng_state().clone()
        proxy = _OneStepOptimizer(baseopt)
        try: update_joint(baseline, proxy, ds, rewards, epochs=1, minibatch=128)
        except _OneStepDone: pass
        if proxy.steps != 1: raise ValueError('Original update fixture must apply exactly one step')
        after_rng = torch.get_rng_state().clone()
        torch.set_rng_state(rng); order = torch.randperm(len(ds)); first = order[:128]; second = order[128:256]
        neutral_stats = _apply_minibatch(neutral, neutralopt, batch, advantages, targets, first)
        if not torch.equal(after_rng, torch.get_rng_state()): raise ValueError('First minibatch RNG differs')
        identical, maxdelta = shared_difference(baseline, neutral)
        base_states = optimizer_by_name(baseline, baseopt)['state']; neutral_states = optimizer_by_name(neutral, neutralopt)['state']
        state_identical = all(fingerprint(state) == fingerprint(neutral_states[mapped_name(name)]) for name, state in base_states.items())
        if not identical or not state_identical: raise ValueError('Neutral update does not reproduce original update exactly')
        active, activeopt = load_task_work_checkpoint(payload)
        active_stats = _apply_minibatch(active, activeopt, batch, advantages, targets, first)
        work = active.task_actor.work_weight; workstate = activeopt.state[work]
        worknorm = float(work.detach().norm())
        if not bool(torch.isfinite(work).all()) or worknorm <= 0 or float(workstate['step']) != 1:
            raise ValueError('Active work column did not receive its first finite update')
        fixture_payload = make_task_work_checkpoint(active, activeopt, source=job, kind='technical_update_fixture')
        fixture = root/'technical_fixtures'/f"seed_{job['seed']}_source{job['step']}_one_step.pt"
        save_checkpoint(fixture, fixture_payload)
        resumed, resumedopt = load_task_work_checkpoint(torch.load(fixture, map_location='cpu', weights_only=False), allow_technical_fixture=True)
        _apply_minibatch(active, activeopt, batch, advantages, targets, second)
        _apply_minibatch(resumed, resumedopt, batch, advantages, targets, second)
        resume_exact = (fingerprint(active.state_dict()) == fingerprint(resumed.state_dict()) and
                        fingerprint(optimizer_by_name(active, activeopt)) == fingerprint(optimizer_by_name(resumed, resumedopt)))
        if not resume_exact: raise ValueError('Resumed numerical continuation differs')
        if (fingerprint(old.state_dict()), fingerprint(oldopt.state_dict())) != old_before or (fingerprint(warm.state_dict()), fingerprint(warmopt.state_dict())) != warm_before:
            raise ValueError('A pristine source/warm start was changed by fixtures')
        steps = [float(v['step']) for v in old_named['state'].values() if v]
        row = {'seed': job['seed'], 'source_step': job['step'], 'existing_decisions': len(ds), 'reconstructed_existing_trajectory': True,
               'old_parameter_tensors_migrated': len(old_named['state']), 'inherited_counter_range': [min(steps), max(steps)],
               'old_moments_counters_exact': True, 'new_work_warm_state': 'lazy_empty_counter0',
               'neutral_update_bitwise_exact': identical, 'neutral_optimizer_state_bitwise_exact': state_identical,
               'neutral_shared_parameter_max_difference': maxdelta, 'active_work_norm_after_first_fixture_step': worknorm,
               'active_work_counter_after_first_fixture_step': 1, 'checkpoint_continuation_bitwise_exact': resume_exact,
               'replay': replay, 'neutral_fixture': neutral_stats, 'active_fixture': active_stats,
               'technical_fixture_optimizer_steps': 5, 'formal_training_episodes': 0, 'formal_optimizer_steps': 0,
               'pristine_warm_start_unchanged': True}
        atomic_json(root/'results'/f"seed_{job['seed']}_source{job['step']}.json", row); results.append(row)
        print(json.dumps(row), flush=True)
    verify(root)
    complete = {'checkpoints': 6, 'existing_trajectory_replays': 6, 'new_factory_policy_rollouts': 0,
                'technical_fixture_optimizer_steps': 30, 'formal_training_episodes': 0, 'formal_optimizer_steps': 0,
                'all_old_states_migrated_exactly': True, 'all_neutral_updates_bitwise_exact': True,
                'all_new_work_first_steps_finite': True, 'all_checkpoint_continuations_bitwise_exact': True,
                'pristine_warm_starts': 6, 'formal_models_unchanged': True, 'technical_gate_passed': True,
                'TTC_improvement_verified': False}
    atomic_json(root/'complete.json', complete)
    atomic_json(root/'warm_start_manifest.json', {f.name: digest(f) for f in (root/'warm_starts').glob('*.pt')})
    atomic_json(root/'next_step_decision.json', {'update_and_optimizer_technical_gate_passed': True,
                'new_training_started': False, 'warm_starts_ready': 6,
                'next_priority': 'Pre-register matched short-training budget, fresh training seeds, fixed validation/selection and held-out pressure cases before any launch',
                'not_verified': 'Whether the task-only work input improves learned TTC or resolves N01 tardiness'})
    text = ['# 任务工作量输入：专用更新与Adam状态迁移核验', '',
            '技术门槛通过。专用批量PPO更新已接通，新输入仅进入任务头；工人头保留原输入。奖励、GAE(γ=1,λ=0.95)、clip=0.2、熵系数0.01、价值系数0.5和全局梯度裁剪0.5均未改变。', '',
            '本轮没有新工况采样或正式短训：只重放6条先前保存的确定性推理轨迹，并在一次性副本上执行30次技术更新（每个检查点5次，另有单测夹具）。这些数据不是新收集的on-policy训练轨迹，副本更新不用于报告调度收益。', '',
            '## 参数与优化器迁移', '',
            '旧文件没有参数名称，因此仅接受已核对冻结源码所确定的18个参数张量顺序和IDs0—17；不是凭新模型编号猜测。旧参数按名字迁移完整动量、二阶矩、步数和超参数，新增64个参数单列同超参数组，惰性空状态对应计数0。新文件保存完整参数名称映射。', '',
            '|seed/来源回合|旧参数张量数|原Adam步数|中性更新完全一致|新连接首步权重范数|保存后续步完全一致|', '|---|---:|---|---|---:|---|']
    for r in results:
        text.append(f"|{r['seed']}/{r['source_step']}|{r['old_parameter_tensors_migrated']}|{r['inherited_counter_range']}|是|{r['active_work_norm_after_first_fixture_step']:.9g}|是|")
    text += ['', '中性控制冻结新增连接，在同一缓存、奖励和首个小批次上与原实现逐参数、逐Adam状态完全一致。启用新增连接的独立副本首步有限且计数为1，而非误用旧参数的千次计数；其后同一固定批次的保存/恢复续步也逐位一致。正式模型、原数据和6个未训练warm start未被测试更新修改。', '',
             '## 批量更新与恢复', '',
             '- 采样回放与更新共用缓存打包、候选掩码及条件工人概率路径；更新前核对任务、工人、联合旧概率。缓存错位或尺度错误在step前拒绝。',
             '- 更新沿用原联合概率比值、完整缓存GAE与相同随机小批次顺序；新增输入不进入工人条件向量。',
             '- warm_starts保存6个迁移完成但未训练的起点；technical_fixtures为测试用副本，默认恢复接口拒绝把它们当训练起点。',
             '- 新检查点含参数名称、模型/优化器schema、Adam状态以及Torch/Python随机数状态；技术续步测试不等于已经实现整个排程训练器的中途恢复。', '',
             '## 下一步与边界', '',
             '目前没有TTC或N01延期改善证据。下一步应先登记配对短训的相同预算、新训练seed、固定验证与选模规则和新留出压力工况，再决定启动；本轮不自动追加回合。', '']
    (root/'专用更新与优化器迁移核验.md').write_text('\n'.join(text), encoding='utf-8')
    atomic_json(root/'status.json', {'phase': 'complete', **complete})
    print(json.dumps(complete), flush=True)


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('prepare'); q.add_argument('parent'); q.add_argument('root')
    q = sub.add_parser('run'); q.add_argument('root'); a = p.parse_args()
    if a.command == 'prepare': prepare(a.parent, a.root)
    else:
        try: run(a.root)
        except Exception:
            (Path(a.root)/'failure.txt').write_text(traceback.format_exc(), encoding='utf-8'); raise


if __name__ == '__main__': main()
