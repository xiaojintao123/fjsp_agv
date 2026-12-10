"""Recover the one reproduced observer failure and finish the registered screen."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

import run_reference_optimization_v10 as coordinator

ROOT, STAGE = coordinator.ROOT, coordinator.STAGE
AUDIT = STAGE / 'observer_recovery'
read, atomic, sha = coordinator.read, coordinator.atomic, coordinator.sha


def main():
    diagnosis = read(AUDIT / 'diagnosis.json')
    assert diagnosis['status'] == 'reproduced' and diagnosis['replay_prefix_exact']
    assert diagnosis['executed_argmax_correct']
    assert not (AUDIT / 'queue_pilot_before_recovery.json').exists(), 'Recovery already started'
    queue = read(STAGE / 'queue_pilot.json')
    assert queue['status'] == 'failed'
    failed = [j for j in queue['jobs'] if j['status'] != 'complete']
    assert len(failed) == 1 and failed[0]['label'] == 'reference_tanh_breakdown_82'
    assert failed[0]['status'] == 'failed'
    atomic(AUDIT / 'queue_pilot_before_recovery.json', queue)
    atomic(AUDIT / 'completion_audit_before_recovery.json', read(STAGE / 'completion_audit_status.json'))
    source_history = STAGE / 'pilot/reference_tanh/breakdown/seed_82/history.jsonl'
    (AUDIT / 'history_before_recovery.jsonl').write_bytes(source_history.read_bytes())
    args = ['reference_screen_observer_recovery_v10.py', 'recover']
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1', PYTHONIOENCODING='utf-8')
    job = failed[0]
    job['previous_attempts'] = [{k: job[k] for k in ('pid', 'started', 'ended', 'exit_code', 'status')}]
    with (AUDIT / 'recovery.log').open('w', encoding='utf8') as log:
        process = subprocess.Popen([sys.executable, '-u', *args], cwd=ROOT, env=env,
            stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        job.update(status='running', pid=process.pid, started=time.time(),
            recovery_args=args, resume_committed_episode=60,
            observer_recovery_sha256=sha(ROOT / args[0]))
        job.pop('ended', None)
        job.pop('exit_code', None)
        queue.update(status='running', recovery='verified observer score-scale correction')
        atomic(STAGE / 'completion_audit_status.json', dict(status='recovering',
            formal_retraining_started=False, updated=time.time()))
        while process.poll() is None:
            queue['updated'] = time.time()
            atomic(STAGE / 'queue_pilot.json', queue)
            time.sleep(2)
        code = process.returncode
    job.update(status='complete' if code == 0 else 'failed', exit_code=code, ended=time.time())
    queue.update(status='complete' if code == 0 else 'failed', updated=time.time())
    atomic(STAGE / 'queue_pilot.json', queue)
    if code:
        atomic(STAGE / 'completion_audit_status.json', dict(status='failed',
            failed_queues=['pilot'], recovery_exit_code=code,
            formal_retraining_started=False, updated=time.time()))
        raise RuntimeError('Recovery failed; preserve the failure and inspect recovery.log')
    assert read(AUDIT / 'recovery_result.json')['status'] == 'complete'
    subprocess.run([sys.executable, 'analyze_reference_screen_v10.py'], cwd=ROOT, env=env, check=True)
    selected = read(STAGE / 'selection.json')
    if selected['screen_passed']:
        plan = read(STAGE / 'screening_plan.json')
        jobs = [dict(label=f'{profile}_{family}_{seed}', status='queued', args=[
            'confirm_reference_screen_v10.py', '--family', family, '--profile', profile, '--seed', str(seed)])
            for family in plan['families'] for seed in plan['training_seeds']
            for profile in ('baseline', selected['selected_profile'])]
        coordinator.run_jobs(jobs, 'confirmation', 2)
    atomic(STAGE / 'pipeline_status.json', dict(status='screen_complete',
        selected_profile=selected['selected_profile'], screen_passed=selected['screen_passed'],
        confirmation_ran=selected['screen_passed'], formal_retraining_started=False,
        reserved_final_test_evaluated=False, observer_recovery=True, updated=time.time()))
    subprocess.run([sys.executable, 'report_reference_optimization_v10.py'], cwd=ROOT, env=env, check=True)
    report = ROOT.parent / 'output/GitHub参考优化筛选结果-v10-2026-11-03.md'
    with report.open('a', encoding='utf8') as stream:
        stream.write('\n## 附加校验恢复记录\n\n'
            'Tanh故障seed82曾在第63回合触发附加校验。确定性重放证明第61、62回合记录逐项相同；'
            '误报来自校验使用scale=1，而实际选择使用scale=6：float32中原始分数相差约1.19e-7，'
            '乘6后恰好并列，实际选择符合既定argmax规则。仅修正观察器的校验尺度，'
            '仍严格校验有效候选及精确执行下标；原训练代码、模型、优化器、随机数状态和登记方案未改。'
            '从最近完整的第60回合快照恢复并补完既定128回合预算，其余15个模型未重跑。'
            '诊断重放另外完成2回合，不计为新的独立训练样本。证据见observer_recovery目录。\n')
    atomic(STAGE / 'completion_audit_status.json', dict(status='complete', exit_code=0,
        report=str(report), report_sha256=sha(report), observer_recovery=True,
        formal_retraining_started=False, updated=time.time()))


if __name__ == '__main__':
    main()
