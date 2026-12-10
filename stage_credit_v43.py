"""Preregistered machine credit audit respecting task->machine->AGV order."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import decoder_audit_v42 as previous
import gaussian_pilot_v41 as training

ROOT = previous.ROOT
STAGE = ROOT / 'experiments/machine_stage_credit_20261120'
read, sha, atomic = previous.read, previous.sha, previous.atomic
SEEDS = (410, 411, 412)
STRATA = ('2/2', '2/3', '3/3')
REPLICATES = 8
REPORT = ROOT.parent / 'output/顺序条件机器信用诊断-v43-2026-11-20.md'


def source(seed):
    return training.folder('baseline', seed)


def lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines() if line.strip()]


def register():
    import torch
    previous.verify()
    assert read(previous.STAGE / 'completion_review.json')['status'] == 'verified_complete'
    assert read(previous.STAGE / 'training_decision.json')['Gaussian_route'] == 'stop'
    assert not (STAGE / 'plan.json').exists()
    refs, windows = {}, []
    for seed in SEEDS:
        root = source(seed)
        state = torch.load(root / 'runtime_previous.pth', map_location='cpu', weights_only=False)
        assert state['episode'] == 290
        first = next(r for r in lines(root / 'updates.jsonl') if r['episode'] > 290)
        cases = [r['problem'] for r in lines(root / 'history.jsonl') if 290 < r['episode'] <= first['episode']]
        windows.append(dict(seed=seed, start=290, end=first['episode'], expected_update=first['update'], problems=cases))
        for name in ('runtime_previous.pth', 'runtime_latest.pth', 'history.jsonl', 'updates.jsonl', 'protocol.json'):
            path = root / name
            refs[str(path)] = sha(path)
    names = ['stage_credit_v43.py', 'stage_credit_worker_v43.py', 'analyze_stage_credit_v43.py', 'live_stage_credit_v43.py']
    helpers = ['machine_counterfactual_v30.py', 'train_gaussian_pilot_v41.py', 'train_candidate_v32.py', 'joint_machine_policy_v41.py']
    (STAGE / 'source').mkdir(parents=True)
    for name in names:
        (STAGE / 'source' / name).write_bytes((ROOT / name).read_bytes())
    plan = dict(client_date='2026-11-20', purpose='compare native machine PPO credit against conditional returns when downstream AGV responds',
        sources='v41 baseline attention candidate, AGV residual OFF; not Gaussian joint candidate or formal2000 replica',
        training_seeds=list(SEEDS), windows=windows, expected_recorded_rollouts=7, expected_states=18,
        state_sampling='2 uniform reservoir states per feasible/normalization stratum2/2,2/3,3/3 per source, on newly replayed prefix only; no TTC/outcome filtering',
        reservoir_seed='private random.Random(430000+training_seed*10+stratum_index)',
        snapshot='after native current machine categorical sampling, before current AGV state construction and sampling; current task/prefix fixed',
        state_lock='all18 states across3 sources, source actors/critics/noise/PopArt, native probabilities and actual MUC advantages locked before any alternative continuation',
        capture_gate='recorded episode TTC/reward/decisions/problem/fingerprint exact; native first MUC density,all role optimizer metrics and step counts exact; sampled states match actual full machine buffer',
        copied_optimization='one original MUC update per source on isolated reconstruction, not a training intervention; count actor/critic steps; retain pre-update policy for all continuations',
        intervention='do(current machine=m), hold observed task fixed, rebuild current AGV observation for m and sample native AGV; later all roles follow frozen native stochastic policies',
        replicates=REPLICATES, exact_expected_continuations=336, original_replay_controls=18,
        randomness='rep0 restores real post-machine RNG and original machine must exactly replay historical suffix; rep1..7 private Torch seeds43000000+source*1000+state_index*10+rep, shared across all machines',
        normalization='identical root RMS per action/stream, then original training observation updates; parameters, critic noise and PopArt frozen; RMS trajectories may differ after intervention',
        physical_gate='all18 original-machine rep0 suffixes reproduce actions/rewards/values/TTC/physical endpoint and terminal RMS/global+environment RNG before opening alternatives; reuse within336',
        external_events='same cloned environment and fault RNG; compare failure/repair calendar on common time horizon; rework/fuzzy transport disabled',
        Q_definition='Q_M(s,task,m)=E[current conditional AGV and future native policy](sum gamma^t reward),gamma0.99; estimate with8 streams',
        baseline_definition='b_M(s,task)=sum feasible m pi_M(m|s,task)*Q_M(s,task,m); do not condition machine baseline on realized downstream AGV',
        credit='retain actual raw and standardized MUC GAE for sampled action; compare conditional centered return estimates and branch GAE; report pre/post native machine probability and sum Q_M*delta_pi',
        metrics=['TTC','full undiscounted paper reward','discounted return','root GAE','paired delta standard error','conditional centered Q mean and stream SE',
            'actual training advantage','native probability before/after actual update','first AGV response','shared-horizon exogenous events'],
        descriptive_pattern='alternative TTC mean at least1% lower,full reward mean higher,at least6/8 streams improve both; descriptive screen,not significance or training gate',
        limits=['7 actual recorded episodes and3 first late MUC buffers,not all6 fixed fault cases',
            'source410/411 are Ag.025 and412 Ag.05; source and severity confounded; report actual J/DDTH/U too',
            '18 stratified roots and8 future-policy streams are not independent training runs',
            'finite-stream Q and critic/GAE use different baselines; sign disagreement is not automatically a code error',
            'post-update local sum Q*delta_pi is not a whole-trajectory TTC intervention or proved improvement',
            'no oracle deployable policy, no change to paper reward/gamma/lambda/MS/sigma, no weakened Lei or new test ranking'],
        new_training_episodes=0, formal_optimizer_steps=0, short_training_started=False, formal_models_replaced=False,
        decision='identify whether evidence favors local conditional credit, discount tradeoff, or weak machine benefit; do not automatically train; require a separately specified single-factor candidate and checks',
        execution='bounded resumable controller, at most2 independent workers, read-only local viewer; no automation',
        v42_plan_sha256=sha(previous.STAGE / 'plan.json'), v42_review_sha256=sha(previous.STAGE / 'completion_review.json'),
        source_inputs=refs, source_sha256={n: sha(ROOT / n) for n in names}, helper_sha256={n: sha(ROOT / n) for n in helpers})
    atomic(STAGE / 'plan.json', plan)
    atomic(STAGE / 'plan_lock.json', dict(sha256=sha(STAGE / 'plan.json')))
    research = STAGE / 'research'
    research.mkdir()
    text = '''# v43 顺序条件机器信用诊断\n\n采用v41原候选baseline三个seed410/411/412，从第290回合快照重建到各自首个MUC前，分别重放291..292、291..292、291..293，共7个已记录回合。仅在隔离副本中重放原有一轮MUC，核对全部角色历史更新指标/步数及实际机器优势，明确统计副本计算；不增加正式训练或替换模型。\n\n每seed在新重建片段中按可行/归一化候选数2/2、2/3、3/3各均匀抽两个状态，共18状态。使用独立reservoir随机源，不能根据TTC筛选。快照位于机器采样之后、AGV构造与采样之前；全部状态和真实训练优势先锁定。\n\n固定当前任务并强制当前机器，重新构造该机器下的AGV观测并按原随机策略选AGV；后续三个角色自然响应。所有参数、critic噪声与PopArt冻结，RMS从相同根快照出发并沿原训练流程更新。每台可行机器8条共同初始化随机流，共336条续跑。rep0原机器必须精确复现历史整段动作/奖励/value/TTC、终态归一化和全部随机数；18条全部通过后才开放替代分支，控制复用在336内。比较共同时间范围内的故障/修复事件。\n\n报告完整TTC和论文奖励、gamma.99折扣回报、根GAE、真实训练标准化优势以及原更新前后该机器的分类概率。条件Q对当前AGV与未来策略取期望，机器基线在所有可行机器上按实际pi加权；不能直接固定已实现的下游AGV来套COMA。每动作仅8条流，报告配对差与SE，不把单条GAE或有限样本Q当真值。\n\n描述性改善模式：替代TTC均值至少降1%、完整奖励均值提高、至少6/8流同时改善。它不是显著性或训练准入门槛。全部状态、机器和负结果保留，不选择最优替代冒充可部署策略。\n\n本片段是实际训练分布，不是六种固定故障网格：410/411为Ag.025，412为Ag.05，故障等级与来源seed有混杂；同时报告Jnew/DDTH/U。18状态也不是18次训练。尚未确认新的代码错误，不自动启动300回合短训，不改变论文公开定义或Lei。\n'''
    (research / 'protocol.md').write_text(text, encoding='utf8')
    (ROOT.parent / 'output/顺序条件机器信用诊断方案-v43-2026-11-20.md').write_text(text, encoding='utf8')
    (research / 'research-log.md').write_text('# Log\n\nLocked actual historical source windows,pre-AGV snapshots,strata,8 streams and336 continuations before new conditional outcomes.\n', encoding='utf8')
    (research / 'research-state.yaml').write_text('phase: preregistered\nnew_training_started: false\n', encoding='utf8')
    (research / 'findings.md').write_text('# Findings\n\nv42 did not support promoting mc32 decoding. Pending baseline conditional machine credit audit.\n', encoding='utf8')
    subprocess.run(['git', 'init', '--quiet', str(STAGE)], check=True)
    subprocess.run(['git', '-C', str(STAGE), 'add', 'plan.json', 'plan_lock.json', 'source', 'research'], check=True)
    subprocess.run(['git', '-C', str(STAGE), 'commit', '--quiet', '-m', 'research(protocol): machine credit with downstream conditional AGV response'], check=True)
    print('registered', sha(STAGE / 'plan.json'), flush=True)


def verify():
    previous.verify()
    p = read(STAGE / 'plan.json')
    assert sha(STAGE / 'plan.json') == read(STAGE / 'plan_lock.json')['sha256']
    assert sha(previous.STAGE / 'plan.json') == p['v42_plan_sha256']
    assert sha(previous.STAGE / 'completion_review.json') == p['v42_review_sha256']
    for name, digest in p['source_sha256'].items():
        assert sha(ROOT / name) == sha(STAGE / 'source' / name) == digest, name
    for name, digest in p['helper_sha256'].items():
        assert sha(ROOT / name) == digest, name
    for name, digest in p['source_inputs'].items():
        assert sha(name) == digest, name
    return p


def run():
    p = verify()
    (STAGE / 'logs').mkdir(exist_ok=True)
    owned = []
    if os.name == 'nt':
        __import__('ctypes').windll.kernel32.SetThreadExecutionState(0x80000001)
    def execute(phase, seeds):
        jobs = []
        for seed in seeds:
            receipt = STAGE / ('capture' if phase == 'capture' else phase) / f'seed_{seed}' / 'complete.json'
            if receipt.exists():
                assert read(receipt)['status'] == 'complete'
                continue
            out = (STAGE / 'logs' / f'{phase}_{seed}.out').open('a', encoding='utf8')
            err = (STAGE / 'logs' / f'{phase}_{seed}.err').open('a', encoding='utf8')
            child = subprocess.Popen([sys.executable, '-X', 'utf8', 'stage_credit_worker_v43.py', phase, '--seed', str(seed)], cwd=ROOT, stdout=out, stderr=err)
            jobs.append((seed, child, out, err)); owned.append(child)
        failures = []
        for seed, child, out, err in jobs:
            code = child.wait(); out.close(); err.close()
            if code:
                failures.append((seed, code))
        assert not failures, (phase, failures)
    try:
        atomic(STAGE / 'queue.json', dict(status='running', phase='capture_first_source', new_training_episodes=0))
        execute('capture', [410])
        atomic(STAGE / 'queue.json', dict(status='running', phase='capture_remaining_sources', new_training_episodes=0))
        execute('capture', [411, 412])
        import stage_credit_worker_v43 as worker
        worker.lock()
        atomic(STAGE / 'queue.json', dict(status='running', phase='original_suffix_replay_gate', new_training_episodes=0))
        execute('control', [410])
        execute('control', [411, 412])
        worker.control_gate()
        atomic(STAGE / 'queue.json', dict(status='running', phase='all_machine_conditional_continuations', new_training_episodes=0))
        execute('branches', [410, 411])
        execute('branches', [412])
        atomic(STAGE / 'queue.json', dict(status='running', phase='analysis_and_review', new_training_episodes=0))
        subprocess.run([sys.executable, '-X', 'utf8', 'analyze_stage_credit_v43.py'], cwd=ROOT, check=True)
        verify()
        atomic(STAGE / 'queue.json', dict(status='complete', phase='verified_complete', new_training_episodes=0, report=str(REPORT)))
        subprocess.run(['git', '-C', str(STAGE), 'add', 'state_lock.json', 'original_gate.json', 'summary.json', 'completion_review.json', 'result_manifest.json', 'research'], check=True)
        subprocess.run(['git', '-C', str(STAGE), 'commit', '--quiet', '-m', 'research(results): conditional machine credit audit with natural AGV response'], check=True)
    except Exception as error:
        for child in owned:
            if child.poll() is None:
                child.terminate()
        for child in owned:
            child.wait()
        atomic(STAGE / 'queue.json', dict(status='failed', error=repr(error), new_training_episodes=0))
        raise
    finally:
        if os.name == 'nt':
            __import__('ctypes').windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['register', 'run'])
    args = parser.parse_args()
    {'register': register, 'run': run}[args.command]()
