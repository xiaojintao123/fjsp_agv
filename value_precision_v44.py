"""Fixed-budget fresh-stream precision and cross-fitted variance diagnostic."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import stage_credit_v43 as old

ROOT = old.ROOT
STAGE = ROOT / 'experiments/conditional_value_precision_20261120'
read, sha, atomic = old.read, old.sha, old.atomic
REPORT = ROOT.parent / 'output/条件价值精度与优势方差核对-v44-2026-11-20.md'
FRESH_STREAMS = 32


def key(spec):
    return f'seed_{spec["seed"]}_state_{spec["state_index"]}'


def stream_seed(spec, index):
    return 44000000 + spec['seed'] * 100000 + spec['state_index'] * 1000 + index


def helper_offset(spec, index):
    # Frozen v43 helper uses this argument only as a reseed offset and metadata.
    # Encoding an explicit seed reuses its exact physical continuation path.
    return stream_seed(spec, index) - (43000000 + spec['seed'] * 1000 + spec['state_index'] * 10)


def path(spec, machine, index):
    return STAGE / 'results' / key(spec) / f'm{machine}_r{index}.json.gz'


def completed(spec):
    return sum(path(spec, m, r).exists() for r in range(FRESH_STREAMS) for m in spec['machine_ids'])


def register():
    old.verify()
    assert read(old.STAGE / 'second_pass_review.json')['status'] == 'verified_complete'
    assert not (STAGE / 'plan.json').exists()
    states = read(old.STAGE / 'state_lock.json')['states']
    assert len(states) == 18
    states = sorted(states, key=lambda s: (s['state_index'], s['seed']))
    seeds = [stream_seed(s, r) for s in states for r in range(FRESH_STREAMS)]
    old_seeds = {43000000 + s['seed'] * 1000 + s['state_index'] * 10 + r for s in states for r in range(1, 8)}
    assert len(seeds) == len(set(seeds)) == 576 and not set(seeds) & old_seeds
    assert all(helper_offset(s, r) > 0 for s in states for r in range(FRESH_STREAMS))
    refs = {str(old.STAGE / name): sha(old.STAGE / name) for name in
        ('plan.json', 'state_lock.json', 'summary.json', 'result_manifest.json', 'completion_review.json', 'second_pass_review.json', 'diagnosis_decision.json')}
    for s in states:
        for name in ('path', 'frozen_policy_path', 'anchor_path'):
            refs[s[name]] = sha(s[name])
    for seed in old.SEEDS:
        folder = old.STAGE / 'capture' / f'seed_{seed}'
        for name in ('MUC_input.pth', 'actual_machine_credit.pth'):
            refs[str(folder / name)] = sha(folder / name)
    names = ['value_precision_v44.py', 'precision_worker_v44.py', 'analyze_precision_v44.py', 'live_precision_v44.py']
    helpers = ['stage_credit_v43.py', 'stage_credit_worker_v43.py', 'joint_machine_policy_v41.py']
    (STAGE / 'source').mkdir(parents=True)
    for name in names:
        (STAGE / 'source' / name).write_bytes((ROOT / name).read_bytes())
    plan = dict(client_date='2026-11-20', purpose='audit conditional-value Monte Carlo precision and advantage-gradient variance before any training change',
        source='same18 v43 baseline roots; current task fixed,AGV and subsequent native stochastic policy respond', jobs=states,
        fresh_streams_per_action=32, new_continuations=1344, bridge_replays=3, total_physical_continuations=1347,
        seed_formula='44000000+training_seed*100000+state_index*1000+fresh_index0..31; unique across576 state/stream pairs; shared across machines of same state',
        helper_seed_encoding='v43 continuation offset = explicit_seed-(43000000+training_seed*1000+state_index*10); verify torch.initial_seed equals explicit seed',
        physical_path='unmodified v43 continuation, frozen parameters/noise/PopArt, root RMS restored then native online observation updates; same cloned exogenous fault state',
        bridge='one original-machine v43 replicate1 continuation at state0 per seed; all actions/rewards/values/outcomes must match cached v43 before fresh evaluation',
        stopping='complete all32 fresh streams for every machine regardless of sign,rank,precision; stop at fixed1344 cap; technical failure pauses dependent work; no automatic extra streams or training',
        convergence='fresh-only first8,16,32 points plus four disjoint blocks of8; v43 original8/secondary7 are exposed reference only,never pooled as new confirmatory data',
        precision='fixed-N approximate Student-t intervals; primary32 family60 targets=18 actual-action centered conditional Q+24 alternative Q differences+18 post-update local expected Q shifts; Bonferroni nominal95%; report pointwise intervals and MC SE too',
        precision_limit='finite32 reward streams may be nonnormal; intervals are approximate MC diagnostics,not exact simultaneous guarantees or independent-training uncertainty',
        resolution='actual-action centered Q simultaneous half-width <=0.1 of original raw GAE normalization scale; TTC paired interval half-width <=1% of mean original-machine TTC; report unresolved/near-zero separately',
        normalization='reuse exact v43 MUC active-only mean/population std+1e-5 and PopArt scale; verify frozen affine normalization maps actual raw GAE to stored standardized advantage; new normalized GAE is offline diagnostic,not rerun MUC normalization',
        score='full machine actor grad log pi(m|cached state,task), original categorical mixture/mask; autograd.grad only,no optimizer; verify sum pi*score near0 and cached probabilities',
        variance='Var[g(m)*z_m] over m~pi and future-policy randomness; decompose within-action future noise and between-action component; use actual native root GAE z with frozen original standardization',
        baselines=['native z unchanged','conditional mean offset c=sum pi*E[z_m]','score-weighted offset c=sum pi*||g_m||^2*E[z_m]/sum pi*||g_m||^2'],
        crossfit='fresh0..15 and16..31: fit scalar action-independent offsets on one fold,evaluate opposite16; both directions,keep all results; never fit using evaluation-fold returns',
        invariant='for each fixed heldout fold and scalar offset,sum pi*g*(z-c) equals sum pi*g*z within floating tolerance; mean policy gradient unchanged at behavior policy',
        variance_scope='on-policy score estimator at frozen state,not clipped multi-epoch PPO/entropy/Adam behavior; conditional baselines are simulation-fitted diagnostic oracles,not deployable learned critics; paired Q estimation variance differs from native training advantage variance',
        variance_headroom_gate=dict(max_both_fold_variance_ratio=.8, min_improving_seed_groups=2, max_seed_variance_ratio=1.05,
            aggregation='ratio of sums of trace variances across roots; each baseline separately; both crossfit directions require20% reduction',
            effect='if passed,only motivates separately validated learned conditional baseline; no automatic training admission or TTC advantage claim'),
        new_training_episodes=0, optimizer_steps=0, formal_models_replaced=False, short_training_started=False,
        execution='maximum2 isolated per-state workers,stream-major pairing,atomic resumable full trace output,read-only local viewer',
        limitations=['same18 stratified training roots and3 seeds,not all6 fixed cases or independent test',
            'source/severity confounded as v43; all negative and unresolved results retained',
            'variance headroom is not training performance; no reward/gamma/lambda/MS/sigma changes or weakened Lei'],
        old_references=refs, source_sha256={n: sha(ROOT / n) for n in names}, helper_sha256={n: sha(ROOT / n) for n in helpers})
    atomic(STAGE / 'plan.json', plan)
    atomic(STAGE / 'plan_lock.json', dict(sha256=sha(STAGE / 'plan.json')))
    research = STAGE / 'research'; research.mkdir()
    text = '''# v44 条件价值精度与优势方差核对\n\n复用v43全部18个冻结根状态，不重新选状态或模型。每台可选机器增加32条全新策略随机流，共1344条新续跑；另用每seed的state0原机器rep1作一次旧轨迹桥接，共3条。32条流不根据效果提前停止，也不因不清楚自动追加；只在技术一致性失败时停止依赖工作。全部结果保留。\n\n固定当前任务，AGV与未来策略正常响应，沿用未改动的v43续跑函数。每个状态/流的明确Torch seed唯一、同状态各机器共用；以可审计偏移参数传入旧函数，并核对torch.initial_seed。参数、critic噪声、PopArt冻结，归一化从根快照按原训练流程更新。\n\n条件价值仅用新流，报告8/16/32累计与四块独立8流。32流主区间为近似Student-t，18条件实际动作优势、24机器Q差和18原更新局部Q变化共60目标作Bonferroni名义95%校正，同时保留逐目标区间与SE。非正态和小样本限制明确，区间不是严格覆盖保证。条件实际优势区间半宽相对原训练GAE归一化尺度<=0.1、TTC配对半宽<=基准均值1%用于描述估计精度；不把近零效应和低精度混在一起。\n\n优势方差使用完整机器actor的score梯度，核对sum pi*score≈0。冻结原MUC的PopArt/active标准化变换，对新流根GAE进行离线坐标对齐。区分机器动作内部的未来随机噪声与动作间分量，不能把配对机器差的Monte Carlo方差直接称作训练优势方差。\n\n两折交叉评估：前16流拟合条件均值偏移或score范数加权偏移，后16流评价；反向再做一次。偏移对同状态所有动作一致，核对行为策略下均值梯度不变。它们是仿真拟合的诊断基线，不是已学会的critic，也不等同于含裁剪、熵、Adam和多epoch的实际PPO更新。\n\n分别考察两种偏移：两个交叉方向的总体方差比都<=0.8、至少两个seed组下降、最差seed组比值<=1.05，才支持下一步验证可学习的条件基线。即使通过也不自动进入300回合短训或宣称TTC改善。0新增训练、0优化器步，公开状态/奖励/gamma/lambda/MS/sigma与正式模型/Lei不变。\n'''
    (research / 'protocol.md').write_text(text, encoding='utf8')
    (ROOT.parent / 'output/条件价值精度与优势方差方案-v44-2026-11-20.md').write_text(text, encoding='utf8')
    (research / 'research-state.yaml').write_text('phase: preregistered\ntraining_started: false\n', encoding='utf8')
    (research / 'research-log.md').write_text('# Log\n\nLocked all18 roots,32 fresh streams,convergence,approximate interval family,crossfit baselines and fixed stop before fresh outcomes.\n', encoding='utf8')
    (research / 'findings.md').write_text('# Findings\n\nv43 estimates were mostly unresolved. Pending fresh precision and honest variance-headroom diagnostic.\n', encoding='utf8')
    literature = research / 'literature'; literature.mkdir()
    (literature / 'variance-baseline.md').write_text('''# Variance baseline reference\n\nGreensmith, Bartlett and Baxter (2004), Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning, JMLR5:1471-1530. https://www.jmlr.org/papers/v5/greensmith04a.html\n\nThe paper analyzes baselines as control variates and derives score-squared weighted variance-minimizing baselines. It studies GPOMDP/average-reward settings, not this PPO scheduler.\n\nLocal diagnostic derivation: for fixed observed upstream context, g_m=grad log pi_m and sum pi_m g_m=0. A scalar offset leaves the mean on-policy score gradient unchanged; its trace second moment is minimized at c=sum pi_m||g_m||^2 E[z_m]/sum pi_m||g_m||^2. Cross-fitting probes headroom without in-sample offset fitting. This does not prove clipped PPO or TTC improvement.\n''', encoding='utf8')
    subprocess.run(['git', 'init', '--quiet', str(STAGE)], check=True)
    subprocess.run(['git', '-C', str(STAGE), 'add', 'plan.json', 'plan_lock.json', 'source', 'research'], check=True)
    subprocess.run(['git', '-C', str(STAGE), 'commit', '--quiet', '-m', 'research(protocol): fresh conditional value precision and crossfit variance'], check=True)
    print('registered', sha(STAGE / 'plan.json'), flush=True)


def verify():
    old.verify()
    p = read(STAGE / 'plan.json')
    assert sha(STAGE / 'plan.json') == read(STAGE / 'plan_lock.json')['sha256']
    for name, digest in p['source_sha256'].items():
        assert sha(ROOT / name) == sha(STAGE / 'source' / name) == digest, name
    for name, digest in p['helper_sha256'].items():
        assert sha(ROOT / name) == digest, name
    for name, digest in p['old_references'].items():
        assert sha(name) == digest, name
    return p


def run():
    p = verify(); (STAGE / 'logs').mkdir(exist_ok=True)
    active = []
    if os.name == 'nt': __import__('ctypes').windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        for seed in old.SEEDS:
            receipt = STAGE / 'preflight' / f'seed_{seed}.json'
            if not receipt.exists():
                subprocess.run([sys.executable, '-X', 'utf8', 'precision_worker_v44.py', 'prepare', '--seed', str(seed)], cwd=ROOT, check=True)
            assert read(receipt)['status'] == 'passed'
        atomic(STAGE / 'preflight/gate.json', dict(status='passed', exact_bridge_replays=3, states_scored=18,
            explicit_seed_namespace_and_score_gradient_verified=True, optimizer_steps=0))
        pending = [s for s in p['jobs'] if completed(s) < len(s['machine_ids']) * FRESH_STREAMS]
        while pending or active:
            while pending and len(active) < 2:
                spec = pending.pop(0); name = key(spec)
                out = (STAGE / 'logs' / f'{name}.out').open('a', encoding='utf8')
                err = (STAGE / 'logs' / f'{name}.err').open('a', encoding='utf8')
                child = subprocess.Popen([sys.executable, '-X', 'utf8', 'precision_worker_v44.py', 'worker', '--seed', str(spec['seed']), '--state', str(spec['state_index'])], cwd=ROOT, stdout=out, stderr=err)
                active.append((spec, child, out, err))
            for entry in list(active):
                spec, child, out, err = entry
                if child.poll() is not None:
                    out.close(); err.close(); active.remove(entry)
                    assert child.returncode == 0, (key(spec), child.returncode)
                    assert completed(spec) == len(spec['machine_ids']) * FRESH_STREAMS
            atomic(STAGE / 'queue.json', dict(status='running', phase='fresh_stream_evaluation', completed=sum(completed(s) for s in p['jobs']), total=1344,
                active=[dict(job=key(s), pid=child.pid) for s, child, _, _ in active], new_training_episodes=0))
            if pending or active: time.sleep(3)
        atomic(STAGE / 'queue.json', dict(status='running', phase='precision_variance_analysis', completed=1344, total=1344))
        subprocess.run([sys.executable, '-X', 'utf8', 'analyze_precision_v44.py'], cwd=ROOT, check=True)
        verify()
        atomic(STAGE / 'queue.json', dict(status='complete', phase='verified_complete', completed=1344, total=1344, report=str(REPORT), new_training_episodes=0))
        subprocess.run(['git', '-C', str(STAGE), 'add', 'summary.json', 'result_manifest.json', 'completion_review.json', 'preflight', 'research'], check=True)
        subprocess.run(['git', '-C', str(STAGE), 'commit', '--quiet', '-m', 'research(results): fixed precision and crossfit variance diagnostic'], check=True)
    except Exception as error:
        for _, child, _, _ in active:
            if child.poll() is None: child.terminate()
        for _, child, out, err in active: child.wait(); out.close(); err.close()
        atomic(STAGE / 'queue.json', dict(status='failed', error=repr(error), new_training_episodes=0))
        raise
    finally:
        if os.name == 'nt': __import__('ctypes').windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('command', choices=['register', 'run'])
    args = parser.parse_args(); {'register': register, 'run': run}[args.command]()
