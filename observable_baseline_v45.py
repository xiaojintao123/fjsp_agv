"""Bounded observable-only conditional-baseline feasibility study (not PPO)."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import candidate_common_v32 as common

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / 'experiments/observable_baseline_20261121'
REPORT = ROOT.parent / 'output/可观测条件基线泛化验证-v45-2026-11-21.md'
SEEDS = (410, 411, 412)
CASES = [dict(jnew=n, Ag=a) for n in (100, 150, 200) for a in (.025, .05)]
read, sha, atomic = common.read, common.sha, common.atomic


def dataset_path(seed, ci, split, index):
    return STAGE / 'data' / f'seed_{seed}' / f'case_{ci}_{split}_{index}.pth'


def key(seed, ci):
    return f'seed_{seed}_case_{ci}'


def verify():
    plan = read(STAGE / 'plan.json')
    assert sha(STAGE / 'plan.json') == read(STAGE / 'plan_lock.json')['sha256']
    amendment = {}
    if (STAGE / 'technical_amendment.json').exists():
        assert sha(STAGE / 'technical_amendment.json') == read(STAGE / 'amendment_lock.json')['sha256']
        amendment = read(STAGE / 'technical_amendment.json')
        assert amendment['original_plan_sha256'] == sha(STAGE / 'plan.json')
    for name, digest in plan['sources'].items():
        assert sha(STAGE / 'source' / name) == digest, name
        expected = amendment.get('sources', {}).get(name, digest)
        assert sha(ROOT / name) == expected, name
        if expected != digest:
            assert sha(STAGE / 'amended_source' / name) == expected, name
    for path, digest in plan['protected'].items():
        assert sha(path) == digest, path
    return plan


def register():
    assert not STAGE.exists(), 'Never overwrite a registered study'
    import value_precision_v44 as prior
    prior.verify()
    source_names = ['observable_baseline_v45.py', 'baseline_worker_v45.py',
                    'baseline_fit_v45.py', 'live_baseline_v45.py']
    protected = dict(prior.read(prior.STAGE / 'plan.json')['source_sha256'])
    protected = {str(ROOT / p): h for p, h in protected.items()}
    for seed in SEEDS:
        base = ROOT / 'experiments/machine_stage_credit_20261120/capture' / f'seed_{seed}'
        for name in ('frozen_policy.pth', 'MUC_input.pth', 'actual_machine_credit.pth'):
            protected[str(base / name)] = sha(base / name)
    jobs = []
    for seed in SEEDS:
        for ci, case in enumerate(CASES):
            for split, indices in [('train', (0, 1)), ('validation', (2,)), ('test', (3,))]:
                for index in indices:
                    jobs.append(dict(seed=seed, case_index=ci, case=case, split=split, index=index,
                        instance_seed=451000 + 100 * ci + index,
                        policy_seed=450000000 + seed * 100000 + ci * 100 + index,
                        path=str(dataset_path(seed, ci, split, index))))
    plan = dict(version=45, client_date='2026-11-21', purpose='observable conditional baseline learnability; no PPO training',
        source_policy='v41 categorical baseline attention candidate, AGV residual off; explicit improvement, not author replica',
        seeds=list(SEEDS), cases=CASES, jobs=jobs, total_frozen_collection_schedules=72,
        split='whole independent instance seeds; test instances absent from all fitting/validation for all policy seeds',
        input='pre-machine normalized machine state and task/shared critic context without critic noise; valid/nonpadding candidate feature mean/std/min/max; candidate counts; pre-action critic value/known frozen PopArt scale and log(scale)',
        prohibited_inputs=['selected machine/index', 'sampled machine weights', 'current downstream AGV action',
            'future failure calendar', 'future rewards/TTC/GAE', 'oracle best machine', 'instance id', 'policy seed id'],
        labels='native raw machine GAE / frozen behavior PopArt std, gamma=.99 lambda=.95; future trajectory is target only',
        fit_population='nonforced machine-active decisions, feasible count>=2; no task or AGV head updates',
        normalizer='per-source historical v44 fixed affine for evaluation only; no test outcome statistics as predictor input',
        prediction_timing='feature vector cached before native machine.act; auxiliary head fitted only on train instances; selected on validation instances; test/root predictions locked before fresh continuations',
        prediction_use='same scalar for every current machine; detached; later PPO integration would cache raw baseline at behavior time then map with the native update affine; no PPO integration in v45',
        models=dict(architecture='MLP64-SiLU-64-SiLU-1', fit_seed=450045, optimizer='Adam', learning_rate=.001,
            batch_size=512, epochs=30, validation_every=5,
            selection='minimum equal-instance validation MSE over epochs0,5,10,15,20,25,30; earliest exact tie; epoch0 train-mean constant; retain all checkpoints and epoch30',
            standardization='fit x mean/std and label mean/std on train only; clip normalized inputs to [-10,10]; no test calibration'),
        families=['per_source', 'leave_seed_out'],
        family_definition='per_source trains/validates own source; leave_seed_out trains/validates only other2 policy seeds, tests entirely held-out seed and entirely unseen instances',
        roots='one uniform reservoir state per source and test case among nonforced machine decisions, fixed reservoir RNG before outcomes; all18 retained',
        new_streams=8, continuation_seed='45000000+source_seed*100000+case_index*1000+stream_index; paired across machines',
        bridge='exact original-RNG continuation at each new root must reproduce full suffix actions/rewards/values/outcome and ending RNG/norm before fresh streams',
        controls=['native z unchanged', 'train-mean constant prediction', 'learned scalar conditional mean',
            'crossfit4/4 simulation conditional mean, diagnostic oracle only'],
        variance='full actor score-vector trace variance over machine and fresh future randomness at each fixed root; frozen historical affine, no PPO clipping/Adam claims',
        predictive_gate=dict(max_equal_instance_MSE_ratio_to_native=.9, min_improving_seeds=2, max_seed_ratio=1.05),
        variance_gate=dict(max_pooled_ratio=.8, min_improving_seeds=2, max_seed_ratio=1.05, min_improving_cases=4),
        admission='both predictive and variance gates must pass for both families; otherwise no paired PPO pilot. Passing supports separately preregistering a pilot, not TTC/Lei superiority',
        uncertainty='fixed8 future streams; descriptive finite-MC diagnostic; 2000 within-seed case-cluster bootstrap replicates, not a reliable training-seed population CI',
        stopping='all72 schedules,all6 heads,all18 root bridges and8 streams/all feasible machines; no outcome-based expansion, architecture search, new PPO schedules, or Lei changes',
        execution='maximum2 isolated Python processes; no original actor/critic/optimizer updates; auxiliary Adam steps separately counted',
        formal_models_replaced=False, sources={n: sha(ROOT / n) for n in source_names}, protected=protected,
        prior_plan_sha256=sha(prior.STAGE / 'plan.json'))
    STAGE.mkdir(parents=True)
    for name in source_names:
        target = STAGE / 'source' / name; target.parent.mkdir(exist_ok=True)
        shutil.copy2(ROOT / name, target)
    for name in ('logs', 'progress', 'research', 'roots', 'heads', 'continuations'):
        (STAGE / name).mkdir()
    atomic(STAGE / 'plan.json', plan)
    atomic(STAGE / 'plan_lock.json', dict(sha256=sha(STAGE / 'plan.json')))
    text = '''# v45 可观测条件基线的离线泛化验证

只验证辅助基线能否学得，不更新调度策略。冻结v41 baseline三个源策略，保留正式复现模型与Lei。覆盖六种故障工况，每个源策略/工况采集两个训练实例、一个验证实例、一个测试实例，共72次冻结策略排程。实例seed按完整实例划分，测试实例从未进入任何头的拟合、标准化或选模。另设留一策略seed的严格泛化检验。

输入只由机器采样前已有的观测组成；只给当前候选集合的排列无关统计。排除已选机器、当前AGV动作、未来故障、结果、实例和seed编号。标签是完成轨迹后算出的原始GAE/源策略PopArt尺度；未来信息只能作标签。固定64/64 SiLU回归头、30个epoch、每5epoch验证；含第0轮训练均值常数。验证集按实例等权MSE选模，末轮也保留。

在18个新测试实例中，各按预定reservoir均匀抽一个非强制选机状态。锁定头、预测、score后，每台机器8条全新未来策略流，AGV正常响应所选机器。先核对18条原RNG续跑与原后缀、结束RNG及归一化精确一致。用完整机器actor score检验条件基线是否降低向量梯度的trace方差，不能把标量优势方差或MSE直接当作策略改善。

评估用既有历史MUC冻结仿射坐标，不用测试标签计算预测输入。若后续集成PPO，必须在行为时缓存原始预测，在更新时显式转换为该次原生PopArt/active优势尺度；本轮只验证代数与停止梯度，不做PPO更新。

预设门槛：两个模型家族分别要求未见实例等权MSE比原生零偏移<=0.9，至少2/3seed改善且最差seed比<=1.05；18根总体梯度方差比<=0.8，至少2/3seed改善、最差<=1.05，且六工况至少四种改善。全部通过才支持另行登记配对短训，不自动开展。8条MC流是有限精度诊断；病例聚类bootstrap不是训练seed总体置信保证。保留全部正负结果。
'''
    (STAGE / 'research/protocol.md').write_text(text, encoding='utf8')
    (STAGE / 'research/research-log.md').write_text('# Log\n\nPreregistered finite observable-only study before data collection.\n', encoding='utf8')
    (STAGE / 'research/research-state.yaml').write_text('phase: preregistered\nPPO_training_started: false\n', encoding='utf8')
    (STAGE / 'research/findings.md').write_text('# Findings\n\nPrior v44 oracle headroom is not learned generalization. Pending offline validation.\n', encoding='utf8')
    (ROOT.parent / 'output/可观测条件基线验证方案-v45-2026-11-21.md').write_text(text, encoding='utf8')
    subprocess.run(['git', 'init', '-q', str(STAGE)], check=True)
    subprocess.run(['git', '-C', str(STAGE), 'add', 'source', 'plan.json', 'plan_lock.json', 'research'], check=True)
    subprocess.run(['git', '-C', str(STAGE), '-c', 'user.name=Codex', '-c', 'user.email=codex@local',
        'commit', '-qm', 'research(protocol): observable conditional baseline heldout feasibility'], check=True)
    print(sha(STAGE / 'plan.json'), flush=True)


def run_parallel(commands, phase):
    pending, active = list(commands), []
    try:
        while pending or active:
            while pending and len(active) < 2:
                name, argv = pending.pop(0)
                out = (STAGE / 'logs' / f'{name}.out').open('a', encoding='utf8')
                err = (STAGE / 'logs' / f'{name}.err').open('a', encoding='utf8')
                child = subprocess.Popen([sys.executable, '-X', 'utf8'] + argv, cwd=ROOT, stdout=out, stderr=err)
                active.append((name, child, out, err))
            for entry in list(active):
                name, child, out, err = entry
                if child.poll() is not None:
                    out.close(); err.close(); active.remove(entry)
                    assert child.returncode == 0, (name, child.returncode)
            atomic(STAGE / 'queue.json', dict(status='running', phase=phase,
                active=[dict(job=n, pid=p.pid) for n, p, _, _ in active], pending=len(pending),
                frozen_schedules_complete=len(list((STAGE / 'data').glob('*/*.pth'))) if (STAGE / 'data').exists() else 0,
                fresh_continuations_complete=len(list((STAGE / 'continuations').glob('*/m*_r*.json.gz'))),
                PPO_optimizer_steps=0))
            if active: time.sleep(2)
    finally:
        for _, p, out, err in active:
            if p.poll() is None: p.terminate()
            p.wait(); out.close(); err.close()


def run():
    plan = verify()
    try:
        run_parallel([(f'collect_{s}', ['baseline_worker_v45.py', 'collect', '--seed', str(s)]) for s in SEEDS], 'frozen_collection')
        subprocess.run([sys.executable, '-X', 'utf8', 'baseline_fit_v45.py', 'fit'], cwd=ROOT, check=True)
        run_parallel([(f'branches_{s}', ['baseline_worker_v45.py', 'branches', '--seed', str(s)]) for s in SEEDS], 'unseen_root_variance')
        subprocess.run([sys.executable, '-X', 'utf8', 'baseline_fit_v45.py', 'analyze'], cwd=ROOT, check=True)
        verify()
        atomic(STAGE / 'queue.json', dict(status='complete', phase='verified_complete',
            frozen_schedules_complete=72, fresh_continuations_complete=len(list((STAGE / 'continuations').glob('*/m*_r*.json.gz'))),
            PPO_optimizer_steps=0, report=str(REPORT)))
    except BaseException as exc:
        atomic(STAGE / 'queue.json', dict(status='failed', error=repr(exc), PPO_optimizer_steps=0))
        raise


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('command', choices=['register', 'run'])
    args = ap.parse_args()
    register() if args.command == 'register' else run()
