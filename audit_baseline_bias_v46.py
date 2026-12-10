"""Read-only, explicitly retrospective diagnosis of v45 variance regressions."""
from pathlib import Path
import argparse
import math
import shutil
import subprocess
import numpy as np
import torch
import observable_baseline_v45 as prior
import baseline_fit_v45 as fit
import stage_credit_worker_v43 as physical

STAGE = prior.ROOT / 'experiments/baseline_bias_audit_20261121'
REPORT = prior.ROOT.parent / 'output/条件基线退化状态偏差审计-v46-2026-11-21.md'


def register():
    assert not STAGE.exists()
    prior.verify()
    STAGE.mkdir(); (STAGE / 'source').mkdir(); (STAGE / 'research').mkdir()
    name = Path(__file__).name; shutil.copy2(__file__, STAGE / 'source' / name)
    plan = dict(status='preregistered_retrospective_audit', scope='all18 exposed v45 roots; no new confirmatory outcome or fit',
        focus=[[410, 5], [411, 2]], source_sha256=prior.sha(__file__),
        prior_manifest_sha256=prior.sha(prior.STAGE / 'completion_manifest.json'),
        quantities=['exact score-variance quadratic in scalar offset', 'ordinary vs score-optimal offset and MC SE',
            'prediction excess variance vs baseline target mismatch', '64 nearest training observations excluding scale coordinate',
            'frozen-head input sensitivity only', 'float32 constant-scale standardization artifact'],
        no_model_updates=True, new_scheduling_episodes=0, auxiliary_optimizer_steps=0)
    prior.atomic(STAGE / 'plan.json', plan)
    prior.atomic(STAGE / 'plan_lock.json', dict(sha256=prior.sha(STAGE / 'plan.json')))
    (STAGE / 'research/protocol.md').write_text('# v46 retrospective bias audit\n\nAll18 exposed roots retained. Exact scalar-variance quadratic separates predictive offset error from ordinary/score-weighted target mismatch. Neighbor labels and fixed-head scale interventions are diagnostic only, never a deployed correction or new test. No optimizer or scheduling updates.\n', encoding='utf8')
    subprocess.run(['git', 'init', '-q', str(STAGE)], check=True)
    subprocess.run(['git', '-C', str(STAGE), 'add', 'plan.json', 'plan_lock.json', 'source', 'research'], check=True)
    subprocess.run(['git', '-C', str(STAGE), '-c', 'user.name=Codex', '-c', 'user.email=codex@local', 'commit', '-qm', 'research(protocol): retrospective baseline bias decomposition'], check=True)


def run():
    prior.verify()
    plan = prior.read(STAGE / 'plan.json')
    assert prior.sha(STAGE / 'plan.json') == prior.read(STAGE / 'plan_lock.json')['sha256']
    assert prior.sha(__file__) == plan['source_sha256']
    manifest = prior.read(prior.STAGE / 'completion_manifest.json')
    assert prior.sha(prior.STAGE / 'completion_manifest.json') == plan['prior_manifest_sha256']
    for name, digest in manifest['files'].items(): assert prior.sha(prior.STAGE / name) == digest, name
    selections = prior.read(prior.STAGE / 'head_selection_lock.json')
    datasets = {}
    for selection in selections.values():
        for job in selection['training_instances']:
            if job['path'] not in datasets: datasets[job['path']] = fit.load(job)
    rows, max_error = [], 0.
    for seed in prior.SEEDS:
        for ci in range(6):
            root = prior.STAGE / 'roots' / prior.key(seed, ci)
            spec = prior.read(root / 'descriptor.json'); snap = physical.load(root / 'snapshot.pkl')
            pred = prior.read(root / 'predictions.json'); a = spec['affine']
            sd = np.load(root / 'scores.npz'); pi, scores = sd['pi'], sd['scores']
            n2 = (scores*scores).sum(1); u = pi @ scores
            raw = np.array([[physical.read_compressed(prior.STAGE / 'continuations' / root.name / f'm{mid}_r{r}.json.gz')['outcome']['suffix_machine_gae']
                for r in range(8)] for mid in spec['machine_ids']])
            z = (raw-a['mu_raw'])/a['sd_raw']; h = (pi*z.mean(1)) @ scores
            aa = float(pi@n2-u@u); bb = float((pi*n2)@z.mean(1)-h@u)
            optimal = bb/aa; ordinary = float(pi@z.mean(1))
            optimal_samples = ((pi*n2)@z - (pi[:,None]*z).T@scores@u)/aa
            ordinary_samples = pi@z
            native,_ = fit.variance(z,pi,scores,0.)
            oracle,_ = fit.variance(z,pi,scores,optimal)
            for family in ('per_source','leave_seed_out'):
                selection = selections[f'{family}_{seed}']
                saved = torch.load(selection['selected_path'], map_location='cpu', weights_only=False)
                head = fit.Head(len(saved['norm']['x_mean'])); head.load_state_dict(saved['state']); head.eval()
                norm = saved['norm']; offset = pred[family]['selected']['offset']
                learned,_ = fit.variance(z,pi,scores,offset)
                quadratic_excess = aa*offset*offset-2*bb*offset
                error = abs((learned-native)-quadratic_excess)/max(1.,abs(learned),abs(native))
                max_error=max(max_error,error); assert error < 1e-10
                ordinary_variance,_ = fit.variance(z,pi,scores,ordinary)
                training = [datasets[j['path']] for j in selection['training_instances']]
                x=np.concatenate([g['x'] for g in training]); y=np.concatenate([g['y'] for g in training])
                zx=np.clip((x-norm['x_mean'])/norm['x_std'],-10,10)
                zr=np.clip((snap['x']-norm['x_mean'])/norm['x_std'],-10,10)
                distances=((zx[:,:-1]-zr[:-1])**2).mean(1); neighbors=np.argsort(distances)[:64]
                neighbor_raw=y[neighbors]*a['popart_scale']
                neutral=snap['x'].copy(); neutral[-1]=norm['x_mean'][-1]
                neutral_raw=float(fit.predict(head,neutral[None],norm)[0]*a['popart_scale'])
                log_column=x[:,-1]
                rows.append(dict(seed=seed,case_index=ci,case=spec['case'],family=family,native_variance=native,
                    learned_variance=learned,variance_ratio=learned/max(native,1e-20),variance_excess=learned-native,
                    predicted_offset=offset,ordinary_MC_offset=ordinary,score_optimal_MC_offset=optimal,
                    ordinary_MC_SE=float(ordinary_samples.std(ddof=1)/math.sqrt(8)),
                    score_optimal_MC_SE=float(optimal_samples.std(ddof=1)/math.sqrt(8)),
                    score_rms=math.sqrt(float(pi@n2)),score_optimal_variance=oracle,
                    prediction_excess_vs_ordinary=learned-ordinary_variance,
                    ordinary_target_mismatch_excess=ordinary_variance-oracle,
                    predicted_regret_vs_score_optimal=aa*(offset-optimal)**2,
                    ordinary_offset_helpful_interval=sorted([0.,2*optimal]),
                    neighbor64_mean_offset=float((neighbor_raw.mean()-a['mu_raw'])/a['sd_raw']),
                    neighbor64_raw_label_std=float(neighbor_raw.std()),nearest_distance=float(distances[neighbors[0]]),
                    neighbor64_distance_mean=float(distances[neighbors].mean()),
                    log_scale_z_before_clipping=float((snap['x'][-1]-norm['x_mean'][-1])/norm['x_std'][-1]),
                    log_scale_train_unique=int(len(np.unique(log_column))),
                    log_scale_train_float64_std=float(log_column.astype(float).std()),
                    log_scale_fitted_float32_std=float(norm['x_std'][-1]),
                    frozen_head_neutralized_scale_offset=(neutral_raw-a['mu_raw'])/a['sd_raw'],
                    quadratic_relative_error=error))
    result=dict(status='complete_retrospective',rows=rows,max_quadratic_relative_error=max_error,
        scope='existing exposed roots and8-stream estimates; neighbors and input interventions are not prospective performance evidence',
        no_model_updates=True,new_scheduling_episodes=0,auxiliary_optimizer_steps=0)
    prior.atomic(STAGE/'audit.json',result)
    lines=['# 条件基线退化状态偏差审计 v46','','本轮只读既有18根状态，0次新增排程、0次优化器更新。所有统计属于已暴露数据的回顾性诊断。','',
        '对标量偏移c，完整score方差严格满足 V(c)=V(0)+a*c²−2*b*c；a=E||g||²−||Eg||²，b=E[||g||²z]−E[gz]·Eg。由此分开预测误差与普通均值目标/score最优目标之间的差别。','',
        '| 状态/头 | 方差比 | 预测偏移 | 普通均值±MCSE | score最优±MCSE | 预测相对普通目标的额外方差 |',
        '|---|---:|---:|---:|---:|---:|']
    focus=[r for r in rows if [r['seed'],r['case_index']] in plan['focus']]
    for r in focus:
        lines.append(f"| {r['seed']}/case{r['case_index']} {r['family']} | {r['variance_ratio']:.3f} | {r['predicted_offset']:.4f} | {r['ordinary_MC_offset']:.4f}±{r['ordinary_MC_SE']:.4f} | {r['score_optimal_MC_offset']:.4f}±{r['score_optimal_MC_SE']:.4f} | {r['prediction_excess_vs_ordinary']:.3f} |")
    lines+=['','完整36个状态/头组合见audit.json。方差最优偏移使用同8条结果估计，属于诊断oracle；其样本内成绩不可当作已学会或可部署的基线。','',
        '固定头屏蔽尺度的预测变化、64个近邻训练观测及常数尺度列的浮点标准化统计均已保存。它们用于定位，不能独立证明移除尺度后能在未见实例改善。','',
        f'二次式最大相对核对误差：{max_error:.3g}。全部原v45文件哈希通过。下一阶段另行登记单因素辅助头尺度对照，新测试实例不用于选模，调度模型保持冻结。']
    text='\n'.join(lines)+'\n'; REPORT.write_text(text,encoding='utf8')
    (STAGE/'research/findings.md').write_text(text,encoding='utf8')
    (STAGE/'research/research-state.yaml').write_text('phase: complete_retrospective\nPPO_training_started: false\n',encoding='utf8')
    prior.atomic(STAGE/'result_manifest.json',dict(files={str(p.relative_to(STAGE)):prior.sha(p) for p in STAGE.rglob('*') if p.is_file() and '.git' not in p.parts and p.name!='result_manifest.json'},report_sha256=prior.sha(REPORT)))
    subprocess.run(['git','-C',str(STAGE),'add','audit.json','result_manifest.json','research'],check=True)
    subprocess.run(['git','-C',str(STAGE),'-c','user.name=Codex','-c','user.email=codex@local','commit','-qm','research(results): separate baseline prediction bias from target mismatch'],check=True)
    print(prior.json.dumps(focus,ensure_ascii=False,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['register','run']);args=ap.parse_args()
    register() if args.command=='register' else run()
