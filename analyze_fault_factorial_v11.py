"""Report all factorial cells, including negative results, without formal-test selection."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import statistics as st

ROOT = Path(__file__).resolve().parent
STAGE = ROOT / 'experiments/fault_factorial_20261103'
OLD = ROOT / 'experiments/reference_optimization_20261103'
REPORT = ROOT.parent / 'output/故障场景探索约束与并列处理拆分结果-v11-2026-11-03.md'
LABEL = dict(control='共同设置，两者都关', cap_only='只加探索约束', tie_only='只改并列处理', both='两者同时使用')


def read(p): return json.loads(p.read_text(encoding='utf8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p, v): p.write_text(json.dumps(v, ensure_ascii=False, indent=2), encoding='utf8')
def change(new, old): return (new / old - 1) * 100


def folder(cell, seed, phase='screening'):
    if seed in (81, 82) and phase == 'screening' and cell in ('control', 'both', 'baseline'):
        profile = dict(control='reference_relu', both='reference_explore', baseline='baseline')[cell]
        return OLD / 'pilot' / profile / 'breakdown' / f'seed_{seed}'
    return STAGE / ('training' if phase == 'screening' else 'replication') / cell / 'breakdown' / f'seed_{seed}'


def validate_rows(result):
    assert result['status'] == 'complete' and len(result['rows']) == 30
    assert all(r['done'] and r['original_instance_preserved'] and math.isfinite(r['ttc'])
               and abs(r['ttc'] - r['independent_ttc']) <= 1e-7 for r in result['rows'])
    assert abs(st.mean(r['ttc'] for r in result['rows']) - result['mean_ttc']) < 1e-7


def mechanism():
    results = {}
    for cell in ('control', 'both'):
        results[cell] = {}
        for seed in (81, 82):
            pair = {}
            for ties in ('off', 'on'):
                item = read(STAGE / 'mechanism' / f'{cell}_seed_{seed}_ties_{ties}/results.json')
                validate_rows(item); pair[ties] = item
            per_case = []
            for ci in range(6):
                means = {k: st.mean(r['ttc'] for r in v['rows'] if r['case_index'] == ci) for k, v in pair.items()}
                per_case.append(dict(case_index=ci, off=means['off'], on=means['on'], change_pct=change(means['on'], means['off'])))
            stats = {}
            for ties, item in pair.items():
                count = sum(r['machine_choices'] for r in item['rows'])
                stats[ties] = dict(machine_choices=count,
                    top_tie_fraction=sum(r['machine_ties'] for r in item['rows']) / count,
                    tie_rule_disagreement_fraction=sum(r['tie_rule_disagreement'] for r in item['rows']) / count,
                    pre_mean_over_one_fraction=sum(r['pre_mean_over_one'] for r in item['rows']) / count,
                    pre_mean_norm=sum(r['pre_mean_norm_sum'] for r in item['rows']) / count,
                    post_mean_norm=sum(r['mean_norm_sum'] for r in item['rows']) / count,
                    scale_rounding_events=sum(r['scale_rounding_tie'] for r in item['rows']))
            results[cell][str(seed)] = dict(off_ttc=pair['off']['mean_ttc'], on_ttc=pair['on']['mean_ttc'],
                change_pct=change(pair['on']['mean_ttc'], pair['off']['mean_ttc']), per_case=per_case, diagnostics=stats)
    write(STAGE / 'mechanism_summary.json', dict(status='complete', schedules=240, training_episodes_added=0,
        effects=results, interpretation='within each fixed checkpoint, only the exact-tie rule is toggled; mean cap stays as trained'))


def values(cell):
    data = {}
    for seed in (81, 82):
        path = folder(cell, seed); progress = read(path / 'progress.json')
        assert progress['episode'] == 128
        history = [json.loads(s) for s in (path / 'history.jsonl').read_text(encoding='utf8').splitlines()]
        assert [r['episode'] for r in history] == list(range(1, 129))
        assert all(r['done'] and math.isfinite(r['ttc']) for r in history)
        validations = [json.loads(s) for s in (path / 'validation.jsonl').read_text(encoding='utf8').splitlines()]
        assert [r['episode'] for r in validations] == [64, 128]
        assert abs(min(r['mean_ttc'] for r in validations) - progress['best_validation_ttc']) < 1e-7
        data[str(seed)] = dict(best=progress['best_validation_ttc'], at_128=validations[-1]['mean_ttc'],
            best_episode=progress['best_episode'], updates=progress['updates'])
    return data


def screen():
    plan = read(STAGE / 'plan.json'); data = {cell: values(cell) for cell in ('baseline', *LABEL)}
    comparisons = {}; eligible = []
    for cell in ('cap_only', 'tie_only', 'both'):
        effects = {s: change(data[cell][s]['best'], data['baseline'][s]['best']) for s in ('81', '82')}
        mean = st.mean(data[cell][s]['best'] for s in effects)
        base = st.mean(data['baseline'][s]['best'] for s in effects)
        pct = change(mean, base); passed = pct <= -5 and max(effects.values()) <= 5
        comparisons[cell] = dict(mean_ttc=mean, baseline_ttc=base, change_pct=pct,
            seed_changes_pct=effects, screen_passed=passed)
        if passed: eligible.append(cell)
    selected = min(eligible, key=lambda k: (comparisons[k]['change_pct'], k)) if eligible else None
    factors = {}
    for metric in ('best', 'at_128'):
        factors[metric] = {}
        for seed in ('81', '82'):
            y = {c: data[c][seed][metric] for c in LABEL}
            factors[metric][seed] = dict(cap_effect_ttc=((y['cap_only']-y['control'])+(y['both']-y['tie_only']))/2,
                tie_effect_ttc=((y['tie_only']-y['control'])+(y['both']-y['cap_only']))/2,
                interaction_ttc=y['both']-y['cap_only']-y['tie_only']+y['control'])
    locks = {}
    if selected:
        for cell in ('baseline', selected):
            for seed in (81, 82):
                path = folder(cell, seed) / 'best'
                locks[f'{cell}/{seed}'] = dict(path=str(path), manifest_sha256=sha(path / 'checkpoint_manifest.json'))
    result = dict(status='complete', values=data, comparison=comparisons, factorial_effects=factors,
        screen_passed=bool(selected), selected_cell=selected, locked_checkpoints=locks,
        plan_sha256=sha(STAGE / 'plan.json'), selected_before_fresh_validation=True,
        formal_retraining_started=False)
    path = STAGE / 'selection.json'
    if path.exists(): assert read(path) == result, 'Selection is already locked'
    else: write(path, result)


def report():
    plan = read(STAGE / 'plan.json'); selection = read(STAGE / 'selection.json')
    assert selection['plan_sha256'] == sha(STAGE / 'plan.json')
    mechanisms = read(STAGE / 'mechanism_summary.json')
    confirmed = False; fresh = {}
    if selection['screen_passed']:
        candidate = selection['selected_cell']; locks = read(STAGE / 'confirmation_lock.json')['checkpoints']
        for cell in ('baseline', candidate):
            fresh[cell] = {}
            for seed in (81, 82, 83):
                item = read(STAGE / 'confirmation' / f'{cell}_seed_{seed}_ties_saved/results.json')
                validate_rows(item)
                assert item['protocol']['manifest_sha256'] == locks[f'{cell}/{seed}']['manifest_sha256']
                fresh[cell][str(seed)] = item['mean_ttc']
        effects = {s: change(fresh[candidate][s], fresh['baseline'][s]) for s in ('81', '82', '83')}
        pct = change(st.mean(fresh[candidate].values()), st.mean(fresh['baseline'].values()))
        confirmed = pct <= -5 and max(effects.values()) <= 5 and effects['83'] < 0
        fresh['comparison'] = dict(change_pct=pct, seed_changes_pct=effects)
    gate = dict(status='complete', fault_screen_passed=selection['screen_passed'],
        selected_cell=selection['selected_cell'], fault_improvement_confirmed=confirmed,
        fresh_validation=fresh, formal_retraining_started=False,
        formal_retraining_ready=False, reserved_final_test_evaluated=False,
        next_step=('cross-family regression for the selected local variant before formal full-budget retraining'
                   if confirmed else 'do not start formal retraining; mechanism or confirmation did not meet the registered criterion'),
        new_screen_models=4, new_screen_training_episodes=512,
        preflight_training_episodes=24, fixed_weight_schedules=240,
        replication_models=2 if selection['screen_passed'] else 0,
        plan_sha256=sha(STAGE / 'plan.json'))
    write(STAGE / 'optimization_gate.json', gate)
    lines = ['# 故障场景探索约束与并列处理贡献拆分（v11）', '',
        '本轮采用完整2×2设计。四格均固定机器侧ReLU、正交初始化、Adam epsilon=1e-5、有效机器动作优势归一化；因子A为均值L2约束1，因子B为最高优先级精确并列时按PDR分数消解。任务/AGV结构、初始化配对、车间、奖励、sigma=1和5/1/5保持原设置。', '',
        '训练seed81/82，各128回合，验证64/128；复用v10“两者都关/同时使用”四个模型，只新增缺失两格的四个模型，共512回合。共同设置四格的主效应与原算法基准的改善分别报告，避免把初始化变化混入两个因子的贡献。', '',
        '## 固定网络下，只切换并列规则', '',
        '以下240次完整评估不增加训练；均值约束维持训练配置。负值表示TTC降低。', '',
        '|已训格|训练seed|原顺序TTC|PDR并列消解TTC|变化|', '|---|---:|---:|---:|---:|']
    for cell, seeds in mechanisms['effects'].items():
        for seed, item in seeds.items():
            lines.append(f'|{LABEL[cell]}|{seed}|{item["off_ttc"]:.2f}|{item["on_ttc"]:.2f}|{item["change_pct"]:+.2f}%|')
    lines += ['', '切换规则会改变后续轨迹；此表估计固定网络下的直接调度影响，不将其解释成独立训练效果。原解码对角格已与v10固定验证均值逐项核对。', '',
        '## 完整学习四格', '', '|训练方案|seed81最佳TTC|seed82最佳TTC|两seed均值|', '|---|---:|---:|---:|']
    for cell in ('baseline', *LABEL):
        x = selection['values'][cell]; a, b = x['81']['best'], x['82']['best']
        lines.append(f'|{LABEL.get(cell,"原算法基准（四格之外）")}|{a:.2f}|{b:.2f}|{(a+b)/2:.2f}|')
    lines += ['', '每格选择64/128固定验证最佳检查点；同时在selection.json报告统一128回合的效应，防止仅靠最佳点解释机制。', '',
        '|因子效应（TTC差值）|最佳验证管线平均|统一128回合平均|', '|---|---:|---:|']
    for label, key in [('探索约束主效应','cap_effect_ttc'),('并列处理主效应','tie_effect_ttc'),('交互效应','interaction_ttc')]:
        a = st.mean(v[key] for v in selection['factorial_effects']['best'].values())
        b = st.mean(v[key] for v in selection['factorial_effects']['at_128'].values())
        lines.append(f'|{label}|{a:+.2f}|{b:+.2f}|')
    lines += ['', '主效应为另一因子两个水平上的平均差；交互项为Y11−Y10−Y01+Y00。均为两个训练种子的探索性估计，不宣称统计显著。', '',
        '## 晋级与新实例确认', '', '|候选|相对原算法基准|达到预设门槛|', '|---|---:|---|']
    for cell, v in selection['comparison'].items():
        lines.append(f'|{LABEL[cell]}|{v["change_pct"]:+.2f}%|{"通过" if v["screen_passed"] else "未通过"}|')
    if selection['screen_passed']:
        lines.append(f'\n已预先锁定候选：{LABEL[selection["selected_cell"]]}。补做独立训练seed83，再用66000–66004新实例验证；所有6工况均保留。')
        lines.append(f'新确认验证总体变化：{fresh["comparison"]["change_pct"]:+.2f}%。额外seed83变化：{fresh["comparison"]["seed_changes_pct"]["83"]:+.2f}%。')
        lines.append('故障改善已通过本轮确认门槛；正式全量重训前仍需其他场景回归。' if confirmed else '新实例或额外训练种子确认未通过，不进入正式重训。')
    else:
        lines.append('\n没有候选达到故障均值降低至少5%、任一配对seed不恶化超过5%的预设条件；没有启用新实例确认或额外seed83训练。')
    lines += ['', '正式2000回合重训未启动；最终测试99001–99020未运行。所有负结果保留。均值约束是本地扩展，并列规则是本地定义；本轮结果不能作为作者精确实现、已达到论文数值或超过Lei的证据。', '',
        '源代码、冻结清单、每条物理完工/TTC独立复算、机器均值范数/并列比例和全部六工况明细见experiments/fault_factorial_20261103。']
    REPORT.write_text('\n'.join(lines)+'\n', encoding='utf8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['mechanism', 'screen', 'report'])
    args = p.parse_args()
    globals()[args.mode]()
