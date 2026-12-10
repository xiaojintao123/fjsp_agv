"""Audit completed pilot learning; report negative results and staged gates faithfully."""
from pathlib import Path
import hashlib,json,math,statistics
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/reference_optimization_20261103'
REPORT=ROOT.parent/'output/GitHub参考优化筛选结果-v10-2026-11-03.md'
NAMES=dict(nominal='新工件到达',breakdown='机器故障')
LABELS=dict(baseline='原基准',reference_relu='参考ReLU',reference_tanh='参考Tanh',reference_explore='参考探索约束')
def read(path):return json.loads(path.read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def bundle(path):
    manifest=read(path/'checkpoint_manifest.json')
    for rel,h in manifest['files'].items():assert Path(rel).name==rel and sha(path/rel)==h

def main():
    plan=read(STAGE/'screening_plan.json');selection=read(STAGE/'selection.json')
    assert selection['plan_sha256']==sha(STAGE/'screening_plan.json')
    queue=read(STAGE/'queue_pilot.json');assert queue['status']=='complete'
    records=[]
    for job in queue['jobs']:
        assert job['status']=='complete'
        profile,family,seed=job['profile'],job['family'],job['seed']
        folder=STAGE/'pilot'/profile/family/f'seed_{seed}'
        history=[json.loads(s) for s in (folder/'history.jsonl').read_text(encoding='utf8').splitlines()]
        assert [r['episode'] for r in history]==list(range(1,129))
        assert all(r['done'] and math.isfinite(r['ttc']) for r in history)
        vals=[json.loads(s) for s in (folder/'validation.jsonl').read_text(encoding='utf8').splitlines()]
        assert [r['episode'] for r in vals]==[64,128]
        progress=read(folder/'progress.json');assert progress['episode']==128
        assert abs(min(v['mean_ttc'] for v in vals)-progress['best_validation_ttc'])<=1e-7
        for path in (folder/'best',folder/'checkpoints/ep_64',folder/'checkpoints/ep_128'):bundle(path)
        records.append(dict(profile=profile,family=family,seed=seed,episodes=128,
            best_episode=progress['best_episode'],validation=vals,updates=progress['updates'],
            best_ttc=progress['best_validation_ttc'],decisions=sum(r['decisions'] for r in history)))
    assert len(records)==16
    confirmation={};confirmation_passed=False
    if selection['screen_passed']:
        cq=read(STAGE/'queue_confirmation.json');assert cq['status']=='complete'
        candidate=selection['selected_profile']
        for family in plan['families']:
            values={profile:[] for profile in ('baseline',candidate)}
            for profile in values:
                for seed in plan['training_seeds']:
                    result=read(STAGE/'confirmation'/profile/family/f'seed_{seed}/results.json')
                    locked=selection['locked_checkpoints'][f'{profile}/{family}/{seed}']
                    assert result['locked_checkpoint']==locked
                    assert sha(STAGE/'pilot'/profile/family/f'seed_{seed}/best/checkpoint_manifest.json')==locked['checkpoint_manifest_sha256']
                    assert all(r['done'] and r['original_instance_preserved'] and abs(r['ttc']-r['independent_ttc'])<=1e-7 for r in result['rows'])
                    values[profile].append(result['mean_ttc'])
            a,b=statistics.mean(values['baseline']),statistics.mean(values[candidate])
            confirmation[family]=dict(baseline_ttc=a,candidate_ttc=b,change_pct=(b/a-1)*100)
        confirmation_passed=all(v['change_pct']<0 for v in confirmation.values())
    for name,value in read(STAGE/'source_v10_hashes.json').items():assert sha(STAGE/'source_v10'/name)==value
    for name,value in read(STAGE/'implementation_hashes.json').items():assert sha(ROOT/name)==value
    gate=dict(status='screen_complete',screen_passed=selection['screen_passed'],selected_profile=selection['selected_profile'],
        confirmation_passed=confirmation_passed,confirmation_results=confirmation,
        formal_retraining_ready=False,formal_retraining_started=False,reserved_final_test_evaluated=False,
        reason=('two-family screen only; transport/rework and additional independent training seeds still need confirmation' if confirmation_passed
            else 'pre-registered screening or fresh validation gate did not pass'),
        pilot_models=16,pilot_training_episodes=2048,paper_schedule_horizon=2000,
        preflight_training_episodes=48,unit_parity_replays=2,records=records,
        scope='local reference-informed machine training choices; no confirmed author implementation')
    (STAGE/'optimization_gate.json').write_text(json.dumps(gate,ensure_ascii=False,indent=2),encoding='utf8')
    lines=['# GitHub参考优化筛选结果（v10）','',
        '日期：2026-11-03。本轮是正式重训前的学习筛选：16模型，各128回合，总2048回合；不是16个2000回合正式模型。原v8/v9、Lei和原比较数据未覆盖。', '',
        '## 方法与公开依据', '',
        '从官方[MAPPO实现](https://github.com/marlbenchmark/on-policy/tree/de66d7a4b23fac2513f56f96f73b3f5cb96695ac)核对正交初始化、动作头gain=.01、Adam epsilon=1e-5和有效动作优势标准化；从[相近FJSP-AGV实现](https://github.com/farhanhanafi/skripsi/tree/006aff77202c330700c12e41fd99b832410d4d7f)核对Tanh选项。均不是已确认的Li论文作者代码。许可证、提交和文件SHA256已保存，未执行下载仓库的训练脚本。',
        '只改变机器侧初始化/训练细节。三智能体仍共同学习；任务与AGV的结构及初始参数按角色种子配对。保留原车间、数据生成、到达/交期、扰动、奖励、单位高斯、5/1/5、128-64-64、6400/512/8和2000回合学习率日程的前128回合。参考探索约束为单独标注的本地参数化变体。',
        '论文未公开的选择没有被倒写成作者定义。任务故障掩码的疑点经单元核对已排除，没有为此制造修复；相近仓库的状态补齐/截断、额外能耗目标和图网络没有混入。', '',
        '## 正确性与设计', '',
        '四种方案、名义与故障场景、训练seed81/82。先通过各方案真实网络更新、固定sigma=1、采样概率/候选索引重建和8连续对比4+4恢复预检，再运行学习筛选。旧基准只做两条金标准回归来检查实现一致性，不用于候选选择。',
        '所有模型均完成128次实际完工；保留64、128两个固定验证点，并按各自验证最小值选检查点。每个检查点manifest及角色/归一化契约已核验。',
        '固定验证种子61000–61004；后续确认验证65000–65004在选择锁定后才开启；预留最终测试99001–99020未运行。不同策略可能有不同转移数和MUC更新次数，本轮对齐回合预算并逐模型报告决策/更新数。', '',
        '## 同预算固定验证结果', '',
        '数值为两个训练种子各自最佳验证均值的平均。每模型仅128回合，不能与旧2000回合模型直接混称同预算比较。', '',
        '|场景|原基准TTC|参考ReLU|参考Tanh|参考探索约束|',
        '|---|---:|---:|---:|---:|']
    for family in plan['families']:
        means={p:statistics.mean(selection['values'][p][family].values()) for p in plan['profiles']}
        lines.append(f'|{NAMES[family]}|{means["baseline"]:.2f}|{means["reference_relu"]:.2f}|{means["reference_tanh"]:.2f}|{means["reference_explore"]:.2f}|')
    lines += ['', '|候选|新到达相对基准|故障相对基准|是否达到预登记筛选条件|','|---|---:|---:|---|']
    for profile,c in selection['comparison'].items():
        lines.append(f'|{LABELS[profile]}|{c["effects"]["nominal"]["change_pct"]:+.2f}%|{c["effects"]["breakdown"]["change_pct"]:+.2f}%|{"通过" if c["screen_passed"] else "未通过"}|')
    lines += ['', '负值表示改善。门槛是在两个场景均改善至少5%，且任一配对训练种子不得恶化超过5%，不是从多个测试结果里只挑最好的一格。全部单种子结果及验证曲线保留在selection.json和各模型目录。', '',
        '## 新确认验证与正式重训状态', '']
    if selection['screen_passed']:
        lines.append(f'预先锁定的候选：{LABELS[selection["selected_profile"]]}。确认验证使用固定的新实例；新到达覆盖完整12工况，故障覆盖6工况。')
        for family,v in confirmation.items():lines.append(f'- {NAMES[family]}：基准{v["baseline_ttc"]:.2f}，候选{v["candidate_ttc"]:.2f}，变化{v["change_pct"]:+.2f}%。')
        lines.append('两场景新确认验证均改善。' if confirmation_passed else '新确认验证未在两场景均改善，不能据此晋级正式重训。')
    else:lines.append('没有候选同时满足两场景及训练种子稳定性门槛，未启用新确认验证集，未进入正式重训。')
    lines += ['', '本轮尚不构成“主方法已超过Lei”的证据。即使这两场景筛选和确认通过，仍需补齐返工、运输及更多独立训练种子；之后冻结方案，按同预算重训并独立评测所有方法。不得把本轮修改称为作者精确实现或以筛掉负结果保证论文结论。', '',
        '实时只读面板地址见live_server.json；方案登记screening_plan.json、筛选selection.json、门禁optimization_gate.json、源代码及队列均保存在experiments/reference_optimization_20261103。']
    REPORT.write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps({k:gate[k] for k in ('screen_passed','selected_profile','confirmation_passed','formal_retraining_started')},ensure_ascii=False))
if __name__=='__main__':main()
