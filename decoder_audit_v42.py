"""Locked, finite inference-only comparison on the existing v41 validation set."""
import argparse
import gzip
import json
import math
import os
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import gaussian_pilot_v41 as old

ROOT = old.ROOT
STAGE = ROOT / 'experiments/machine_decoder_audit_20261120'
read, sha, atomic = old.read, old.sha, old.atomic
DECODERS = ('mean', 'mc32')
REPORT = ROOT.parent / 'output/机器解码固定模型对照-v42-2026-11-20.md'


def rows(job):
    folder = STAGE / 'results' / job['key']
    return [read(folder / f'c{ci}_i{seed}_{mode}.json')
            for ci in range(6) for seed in (141001, 141002) for mode in DECODERS
            if (folder / f'c{ci}_i{seed}_{mode}.json').exists()]


def register():
    import numpy as np
    p = old.verify()
    assert read(old.STAGE / 'completion_review.json')['status'] == 'verified_complete'
    assert not (STAGE / 'plan.json').exists()
    lock = read(old.STAGE / 'test_lock.json')
    jobs = {}
    for identity, ref in lock['models'].items():
        arm, seed, label = identity.split('/')
        ep = ref['ref']['episode']
        key = f'{arm}_{seed}_ep{ep}'
        job = jobs.setdefault(key, dict(key=key, arm=arm, training_seed=int(seed), episode=ep,
            checkpoint=ref['checkpoint'], checkpoint_manifest_sha256=ref['ref']['manifest_sha256'], labels=[]))
        assert job['checkpoint'] == ref['checkpoint']
        job['labels'].append(label)
    jobs = list(jobs.values())
    assert len(jobs) == 9
    names = ['decoder_audit_v42.py', 'machine_decoder_v42.py', 'check_decoder_v42.py', 'live_decoder_v42.py']
    (STAGE / 'source').mkdir(parents=True)
    for name in names:
        (STAGE / 'source' / name).write_bytes((ROOT / name).read_bytes())
    # Antithetic pairs are fixed integration points, never selected by outcomes.
    gen = np.random.default_rng(143032)
    z = gen.standard_normal((16, 3)).astype(np.float32)
    noise = np.concatenate((z, -z), axis=0)
    atomic(STAGE / 'noise_bank.json', dict(seed=143032, samples=32,
        construction='16 iid standard Normal vectors and their negatives; 32 fixed antithetic points', z=noise.tolist()))
    references = {str(old.STAGE / n): sha(old.STAGE / n) for n in
        ('plan.json', 'test_lock.json', 'completion_review.json', 'summary.json')}
    for arm in old.ARMS:
        for seed in old.SEEDS:
            path = old.folder(arm, seed) / 'validation.jsonl'
            references[str(path)] = sha(path)
    plan = dict(client_date='2026-11-20', purpose='diagnose machine latent-sampling versus mean-decoding gap without training',
        method_status='inference improvement diagnostic; not exact author method or independent efficacy test',
        arms=list(old.ARMS), training_seeds=list(old.SEEDS), labels=['selected', 'final'], jobs=jobs,
        cases=p['cases'], validation_instances=p['validation_seeds'],
        logical_rows=288, physical_schedules=216, unique_checkpoints=9, training_models=6,
        new_training_episodes=0, optimizer_steps=0, formal_models_replaced=False,
        checkpoint_selection='reuse all selected/final refs locked by v41; never reselect by decoder outcomes; deduplicate identical checkpoints',
        decoder_mean='native deterministic mean weights and categorical argmax',
        decoder_mc32='for each machine state: average the 32 full masked conditional Categorical probabilities at w=mu+z, then take one argmax; query/residual held fixed at that state; sigma=1',
        samples='same locked 16 antithetic pairs, all models/states/cases; no global RNG consumption, no choice of integration bank by TTC',
        noise_bank_sha256=sha(STAGE / 'noise_bank.json'),
        ties='torch argmax first maximum for both decoders; preserve original candidate ordering',
        feasibility='preserve full original normalization scope including broken-machine mask -1; execute only mask>0; forced single candidate is delta, no extra latent sampling',
        controls='all three actors/critics/optimizers/RMS/noise/PopArt frozen; task and AGV retain native policy; later task/AGV actions may respond to changed machine/environment',
        baseline_limit='baseline was trained without Gaussian weight noise; its mc32 arm is a sensitivity control, not its trained marginal policy',
        validation_limit='141001/141002 were used by v41 selection; all outcomes here are mechanism/development validation, not fresh test evidence; v41 negative test remains unchanged',
        execution='9 checkpoint jobs, maximum2 isolated workers, each fixed case/instance pair mean then mc32; resumable per-row atomic output, bounded controller; no automatic training',
        preflight='synthetic vectorized-vs-serial probability, mask/floor/single, mean-vs-native, no-RNG-side-effects; first complete case/instance pair for each training arm reused in216',
        regression_gate='every mean row must reproduce that checkpoint original validation TTC/reward/fingerprint within1e-7; each machine mean action/raw/value matches native; task/AGV delegated unchanged',
        traces='both decoders evaluated as shadow on each own visited machine state; save all candidate features/mask/raw/conditional probabilities and executed role actions; verify shared trajectory prefix before first machine divergence',
        timing='CPU one torch thread; perf_counter_ns for executed machine policy actor+critic+decoder only, excludes shadow diagnostics/serialization; process CPU and whole instrumented schedule wall separately; per-row timing noisy under2worker execution',
        timing_probe='up to8 evenly spaced nonforced mean-trajectory states per schedule; alternating mean/mc32 clean-policy calls,1warmup then5 repeats; paired same inputs, no environment changes',
        metrics=['TTC','complete paper reward','case/seed paired win rate','same-state shadow machine disagreement','stratum2/2-2/3-3/3','machine inference mean/p50/p95','matched-input latency','full instrumented wall/CPU'],
        development_gate=dict(mean_TTC_reduction_pct=3., min_improving_training_seeds=2,
            max_seed_regression_pct=2., both_labels_required=True, apply_separately_to_each_training_arm=True),
        decision='if Gaussian mc32 passes both-label development gate, register inference candidate only; report its gap to baseline mean too; if not, stop Gaussian route and prioritize baseline machine credit assignment; no claim of new bug or superiority to Lei',
        followup='any credit-assignment change requires separately fixed implementation/probability checks before paired3freshseeds300episode short training; no automatic2000 or new Lei run',
        frozen_v41_references=references, source_sha256={n: sha(ROOT / n) for n in names})
    atomic(STAGE / 'plan.json', plan)
    atomic(STAGE / 'plan_lock.json', dict(sha256=sha(STAGE / 'plan.json')))
    research = STAGE / 'research'
    research.mkdir()
    protocol = '''# v42 固定模型的机器解码对照\n\n锁定v41全部六模型的selected/final检查点（9个唯一检查点），不重新选模。既有验证实例141001/141002覆盖全部六种故障工况；两种解码共216条实际排程、288条逻辑结果，相同检查点复用。\n\nmean保持均值权重直接选机；mc32在同一状态使用预先锁定的32个高斯积分点（16对正负样本、sigma1），分别计算含机器残差、MS1与5%均匀混合的完整分类概率，先平均概率再取一次argmax。不是平均权重、平均logit、多次排程挑最好，也不访问未来结果。所有模型共用同一噪声表，不消耗仿真或全局随机数。原候选没有高斯权重训练，其mc32只作敏感性对照。\n\n参数、优化器、三个角色RMS、噪声和PopArt不变。任务和AGV策略不改；机器导致未来状态变化时，它们可以自然响应，不能写成整条轨迹动作相同。每条mean排程须复现原检查点验证TTC、奖励和实例指纹，每次机器mean输出与原函数一致。mc32向量概率与逐样本串行参考核对；失效/故障掩码、单候选、概率下限及RNG无副作用必须通过。\n\n记录全部实际动作及每个已访问选机状态的两种影子选择、完整概率、候选层。两分支在首次机器差异前动作与输入应一致；影子变化率不是TTC因果贡献。记录TTC、完整奖励、各seed/各工况胜率、机器推理耗时及整个诊断排程耗时。推理时间排除影子探针和写盘；另以mean轨迹固定等距抽取最多8个多候选状态，交替进行两种解码的同输入计时（1次预热、5次重复）。CPU单线程，最多两个独立工作进程，保留全部结果。\n\n分别对两训练组判断mc32相对自身mean：selected与final都须均值TTC至少降低3%、至少两个seed改善、最差seed退化不超过2%。高斯组通过仅支持登记推理候选；同时报告对原候选mean的差距，不宣称超过Lei。未通过则停止高斯路线，回到原候选机器信用分配诊断。既有验证数据已经暴露，本轮不是独立测试，不能改写v41的失败结果；不据此选采样次数或噪声表。\n\n0训练、0优化器更新，不自动短训。只有明确新的信用分配候选、通过一致性检查后，才另行锁定三个新seed每臂300回合方案。\n'''
    (research / 'protocol.md').write_text(protocol, encoding='utf8')
    (research / 'research-state.yaml').write_text('phase: preregistered\ntraining_started: false\n', encoding='utf8')
    (research / 'research-log.md').write_text('# Log\n\nLocked checkpoints,32 integration points,all validation pairs,timing and gate before decoder outcomes.\n', encoding='utf8')
    (research / 'findings.md').write_text('# Findings\n\nPending inference diagnostic. v41 did not pass the independent-test performance gate.\n', encoding='utf8')
    (ROOT.parent / 'output/机器解码固定模型对照方案-v42-2026-11-20.md').write_text(protocol, encoding='utf8')
    subprocess.run(['git', 'init', '--quiet', str(STAGE)], check=True)
    subprocess.run(['git', '-C', str(STAGE), 'add', 'plan.json', 'plan_lock.json', 'noise_bank.json', 'source', 'research'], check=True)
    subprocess.run(['git', '-C', str(STAGE), 'commit', '--quiet', '-m', 'research(protocol): frozen six-model mean versus mc32 decoding'], check=True)
    print('registered', sha(STAGE / 'plan.json'), flush=True)


def verify(checkpoints=True):
    old.verify()
    p = read(STAGE / 'plan.json')
    assert sha(STAGE / 'plan.json') == read(STAGE / 'plan_lock.json')['sha256']
    assert sha(STAGE / 'noise_bank.json') == p['noise_bank_sha256']
    for name, digest in p['source_sha256'].items():
        assert sha(ROOT / name) == sha(STAGE / 'source' / name) == digest, name
    for name, digest in p['frozen_v41_references'].items():
        assert sha(name) == digest, name
    if checkpoints:
        for job in p['jobs']:
            dest = Path(job['checkpoint'])
            assert sha(dest / 'checkpoint_manifest.json') == job['checkpoint_manifest_sha256']
            for name, digest in read(dest / 'checkpoint_manifest.json')['files'].items():
                assert sha(dest / name) == digest
    return p


def group(pairs):
    a = st.mean(r['mean_TTC'] for r in pairs)
    b = st.mean(r['mc32_TTC'] for r in pairs)
    return dict(pairs=len(pairs), mean_TTC=a, mc32_TTC=b, TTC_change_pct=100 * (b / a - 1),
        wins=sum(r['mc32_TTC'] < r['mean_TTC'] - 1e-7 for r in pairs),
        losses=sum(r['mc32_TTC'] > r['mean_TTC'] + 1e-7 for r in pairs),
        mean_reward_delta=st.mean(r['mc32_reward'] - r['mean_reward'] for r in pairs))


def summarize():
    p = verify()
    summary = dict(status='complete', physical_schedules=216, logical_results=288,
        training_episodes=0, optimizer_steps=0, independent_test=False, results={}, pairs={})
    manifest = {}
    for arm in p['arms']:
        summary['results'][arm] = {}
        summary['pairs'][arm] = {}
        for label in p['labels']:
            pairs = []
            for job in p['jobs']:
                if job['arm'] != arm or label not in job['labels']:
                    continue
                stored = rows(job)
                assert len(stored) == 24
                for ci in range(6):
                    for instance in p['validation_instances']:
                        r = {mode: next(x for x in stored if (x['case_index'], x['instance'], x['decoder']) == (ci, instance, mode)) for mode in DECODERS}
                        assert r['mean']['workload_fingerprint'] == r['mc32']['workload_fingerprint']
                        pairs.append(dict(training_seed=job['training_seed'], case_index=ci, instance=instance,
                            mean_TTC=r['mean']['ttc'], mc32_TTC=r['mc32']['ttc'], mean_reward=r['mean']['reward'],
                            mc32_reward=r['mc32']['reward'], prefix=r['mc32']['paired_prefix_check']))
                        for v in r.values():
                            for path in (v['result_path'], v['trace_path']):
                                manifest[path] = sha(STAGE / path)
            assert len(pairs) == 36
            result = dict(all=group(pairs), by_seed={str(s): group([r for r in pairs if r['training_seed'] == s]) for s in p['training_seeds']},
                by_case={str(ci): group([r for r in pairs if r['case_index'] == ci]) for ci in range(6)})
            changes = [r['TTC_change_pct'] for r in result['by_seed'].values()]
            g = p['development_gate']
            result['gate'] = dict(mean_improvement=result['all']['TTC_change_pct'] <= -g['mean_TTC_reduction_pct'],
                seed_consistency=sum(x < 0 for x in changes) >= g['min_improving_training_seeds'], worst_seed=max(changes) <= g['max_seed_regression_pct'])
            result['gate_passed'] = all(result['gate'].values())
            summary['results'][arm][label] = result
            summary['pairs'][arm][label] = pairs
    summary['inference_candidate_eligible'] = {arm: all(r['gate_passed'] for r in label.values()) for arm, label in summary['results'].items()}
    summary['next_direction'] = ('register_Gaussian_inference_candidate_only' if summary['inference_candidate_eligible']['gaussian_joint']
        else 'stop_Gaussian_route_and_audit_baseline_machine_credit_assignment')
    timing = {}
    shadow = {}
    for arm in p['arms']:
        for label in p['labels']:
            for mode in DECODERS:
                values = [r for job in p['jobs'] if job['arm'] == arm and label in job['labels'] for r in rows(job) if r['decoder'] == mode]
                calls = sum(r['inference_timing']['calls'] for r in values)
                timing[f'{arm}/{label}/{mode}'] = dict(calls=calls,
                    call_weighted_mean_ms=sum(r['inference_timing']['total_ns'] for r in values) / calls / 1e6,
                    schedule_wall_mean_seconds=st.mean(r['instrumented_wall_seconds'] for r in values),
                    schedule_CPU_mean_seconds=st.mean(r['instrumented_CPU_seconds'] for r in values))
                shadow[f'{arm}/{label}/{mode}'] = dict(nonforced=sum(r['shadow']['nonforced'] for r in values),
                    disagreements=sum(r['shadow']['disagreements'] for r in values),
                    disagreement_pct=100 * sum(r['shadow']['disagreements'] for r in values) / max(1, sum(r['shadow']['nonforced'] for r in values)))
    summary['timing'] = timing
    summary['shadow'] = shadow
    summary['Gaussian_vs_baseline'] = {}
    for label in p['labels']:
        b = summary['results']['baseline'][label]['all']
        a = summary['results']['gaussian_joint'][label]['all']
        summary['Gaussian_vs_baseline'][label] = dict(gaussian_mean_vs_baseline_mean_pct=100 * (a['mean_TTC'] / b['mean_TTC'] - 1),
            gaussian_mc32_vs_baseline_mean_pct=100 * (a['mc32_TTC'] / b['mean_TTC'] - 1),
            gaussian_mc32_vs_baseline_mc32_pct=100 * (a['mc32_TTC'] / b['mc32_TTC'] - 1))
    atomic(STAGE / 'summary.json', summary)
    atomic(STAGE / 'result_manifest.json', dict(files=manifest, plan_sha256=sha(STAGE / 'plan.json')))
    lines = ['# 固定模型的机器解码对照（v42）', '', '全部六个训练模型、9个唯一selected/final检查点，六故障工况×两个既有验证实例。完成216条实际排程、288条逻辑结果；0训练、0优化器更新。', '',
        '| 训练组 | 口径 | mean TTC | mc32 TTC | 变化 | 胜/36 | 开发门槛 |', '|---|---|---:|---:|---:|---:|---|']
    for arm, labels in summary['results'].items():
        for label, value in labels.items():
            r = value['all']
            lines.append(f'|{arm}|{label}|{r["mean_TTC"]:.2f}|{r["mc32_TTC"]:.2f}|{r["TTC_change_pct"]:+.3f}%|{r["wins"]}/36|{value["gate_passed"]}|')
    lines += ['', '## 各训练seed', '', '| 训练组 | 口径 | seed | TTC变化 | 胜/12 |', '|---|---|---|---:|---:|']
    for arm, labels in summary['results'].items():
        for label, result in labels.items():
            for seed, r in result['by_seed'].items():
                lines.append(f'|{arm}|{label}|{seed}|{r["TTC_change_pct"]:+.3f}%|{r["wins"]}/12|')
    lines += ['', '## 六种故障工况', '', '| 训练组 | 口径 | 工况序号 | TTC变化 | 胜/6 |', '|---|---|---|---:|---:|']
    for arm, labels in summary['results'].items():
        for label, result in labels.items():
            for ci, r in result['by_case'].items():
                lines.append(f'|{arm}|{label}|{ci}|{r["TTC_change_pct"]:+.3f}%|{r["wins"]}/6|')
    lines += ['', '## 机器推理与同状态选择差异', '', '| 组/口径/解码 | 机器推理均值ms | 多候选同状态分歧率 |', '|---|---:|---:|']
    for key, r in timing.items():
        lines.append(f'|{key}|{r["call_weighted_mean_ms"]:.4f}|{shadow[key]["disagreement_pct"]:.2f}%|')
    lines += ['', '机器推理时间包含actor、critic和所用解码，排除影子诊断与写盘；两个进程并发，耗时受调度影响。每排程另保存同输入交替重复计时，不能把含双解码探针的整段诊断时间称作纯生产实时性。影子分歧在各自访问状态计算，不等于TTC因果贡献。', '',
        '## 决定与边界', '', '下一方向：' + summary['next_direction'], '',
        '开发门槛分别作用于每训练组：selected与final均须平均TTC改善至少3%、至少2/3seed改善、最差seed退化不超过2%。原v41独立测试失败结论保持。高斯组通过也只支持登记推理候选，不自动增加训练。', '',
        '既有验证集已用于选模，本轮是机制诊断，不是新的独立测试；相同检查点两口径复用，36对不等于36次独立训练。原候选训练无高斯权重采样，其mc32是敏感性对照。32个积分点固定共用、先平均完整概率后选机，不按TTC选择采样表或排程。', '',
        '任务和AGV参数及所有RMS冻结，未来动作可因环境变化自然响应。未新增Lei对照，不能据此宣称优于Lei。完整分层、时间原始值、每决策轨迹与检查在本实验目录。']
    REPORT.write_text('\n'.join(lines) + '\n', encoding='utf8')
    (STAGE / 'research/findings.md').write_text('\n'.join(lines) + '\n', encoding='utf8')
    (STAGE / 'research/research-state.yaml').write_text('phase: complete\ntraining_started: false\nnext_direction: ' + summary['next_direction'] + '\n', encoding='utf8')
    return summary


def run():
    p = verify()
    (STAGE / 'logs').mkdir(exist_ok=True)
    active = []
    if os.name == 'nt':
        __import__('ctypes').windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        if not (STAGE / 'preflight/policy_checks.json').exists():
            subprocess.run([sys.executable, '-X', 'utf8', 'check_decoder_v42.py'], cwd=ROOT, check=True)
        assert read(STAGE / 'preflight/policy_checks.json')['status'] == 'passed'
        if not (STAGE / 'preflight/physical_gate.json').exists():
            for arm in p['arms']:
                job = next(j for j in p['jobs'] if j['arm'] == arm)
                subprocess.run([sys.executable, '-X', 'utf8', 'machine_decoder_v42.py', '--job', job['key'], '--limit-pairs', '1'], cwd=ROOT, check=True)
                first = [r for r in rows(job) if r['case_index'] == 0 and r['instance'] == 141001]
                assert len(first) == 2 and next(r for r in first if r['decoder'] == 'mean')['original_validation_exact']
            atomic(STAGE / 'preflight/physical_gate.json', dict(status='passed', schedules_reused=4, additional_schedules=0,
                both_training_arms=True, original_mean_reproduced=True, plan_sha256=sha(STAGE / 'plan.json')))
        pending = [j for j in p['jobs'] if len(rows(j)) < 24]
        while pending or active:
            while pending and len(active) < 2:
                job = pending.pop(0)
                out = (STAGE / 'logs' / f'{job["key"]}.out').open('a', encoding='utf8')
                err = (STAGE / 'logs' / f'{job["key"]}.err').open('a', encoding='utf8')
                child = subprocess.Popen([sys.executable, '-X', 'utf8', 'machine_decoder_v42.py', '--job', job['key']], cwd=ROOT, stdout=out, stderr=err)
                active.append((job, child, out, err))
            for entry in list(active):
                job, child, out, err = entry
                if child.poll() is not None:
                    out.close(); err.close(); active.remove(entry)
                    assert child.returncode == 0, (job['key'], child.returncode)
                    assert len(rows(job)) == 24
            completed = sum(len(rows(j)) for j in p['jobs'])
            atomic(STAGE / 'queue.json', dict(status='running', phase='frozen_decoder_evaluation', physical_completed=completed, physical_total=216,
                logical_completed=sum(len(rows(j)) * len(j['labels']) for j in p['jobs']), logical_total=288,
                active=[dict(job=j['key'], pid=child.pid) for j, child, _, _ in active], training_episodes=0))
            if pending or active:
                time.sleep(3)
        summary = summarize()
        atomic(STAGE / 'queue.json', dict(status='complete', physical_completed=216, logical_completed=288, training_episodes=0,
            report=str(REPORT), next_direction=summary['next_direction']))
        subprocess.run(['git', '-C', str(STAGE), 'add', 'summary.json', 'result_manifest.json', 'preflight', 'research'], check=True)
        subprocess.run(['git', '-C', str(STAGE), 'commit', '--quiet', '-m', 'research(results): complete frozen machine decoder validation'], check=True)
    except Exception as error:
        for _, child, _, _ in active:
            if child.poll() is None:
                child.terminate()
        for _, child, out, err in active:
            child.wait(); out.close(); err.close()
        atomic(STAGE / 'queue.json', dict(status='failed', error=repr(error), training_episodes=0))
        raise
    finally:
        if os.name == 'nt':
            __import__('ctypes').windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['register', 'run', 'summarize'])
    args = parser.parse_args()
    {'register': register, 'run': run, 'summarize': summarize}[args.command]()
