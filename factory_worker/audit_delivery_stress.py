"""Pre-registered, witnessed deadline stress diagnostics; no training."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
from statistics import mean
import traceback

from .atomic_io import atomic_json
from .paired_common import digest, fingerprint
from .runner import torch_runtime
from .audit_task_information import finish, dump_gz
from .task_information import MODES
from .delivery_stress_data import make_profile, make_case


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verify(root):
    root = Path(root)
    if digest(root/'plan.json') != (root/'plan.sha256').read_text().strip():
        raise ValueError('Registered plan changed')
    p = read(root/'plan.json')
    for path, wanted in p['protected_artifacts'].items():
        if digest(path) != wanted:
            raise ValueError('Existing model/data changed: '+path)
    for name, wanted in read(root/'source_manifest.json').items():
        if digest(root/'source'/'factory_worker'/name) != wanted:
            raise ValueError('Frozen source changed: '+name)
    return p


def prepare(previous, root):
    previous = Path(previous).resolve(); root = Path(root).resolve()
    if root.exists():
        raise ValueError('Use a new output directory')
    old = read(previous/'plan.json')
    profiles = [{'profile_seed': 29000+i, 'normal_order_quantity': 1 if i < 2 else 2,
                 'urgent_arrival_day': 2 if i % 2 == 0 else 4} for i in range(4)]
    cases = []
    for i, prof in enumerate(profiles):
        for j, slack in enumerate((0., 60.)):
            for k, scenario in enumerate(('S2', 'S0')):
                cases.append({**prof, 'scenario': scenario, 'slack_minutes': slack,
                              'data_seed': 39000+i*4+j*2+k})
    protected = {m['path']: m['sha256'] for m in old['models']}
    protected[old['base_bundle']] = old['base_bundle_sha256']
    for c in old['diagnostic_cases']:
        protected[c['path']] = c['sha256']
    for name, wanted in read(previous/'dataset_manifest.json').items():
        protected[str(previous/'datasets'/name)] = wanted
    for name, wanted in read(previous/'source_manifest.json').items():
        path = previous/'source'/'factory_worker'/name
        if digest(path) != wanted:
            raise ValueError('Previous frozen source changed: '+name)
        protected[str(path)] = wanted
    plan = {
        'date': '2026-11-24', 'previous_information_audit': str(previous),
        'base_bundle': old['base_bundle'], 'models': old['models'], 'protected_artifacts': protected,
        'profiles': profiles, 'cases': cases, 'modes': list(MODES),
        'construction': {
            'witness': 'Exactly one EDD/fastest-crew joint S2 schedule per profile, using fixed provisional priority dates H/4,H/2,3H/4',
            'promises': 'Every order due = its final-unit receipt in that same joint S2 witness +0 or60productive minutes',
            'existing_expedite': 'N01 announced at1workday; normal releases0; urgent U01 release at registered2or4workdays',
            'absence_pair': 'S0 removes absences only; all order quantities, promises, releases, materials, equipment, duration factors match S2',
            'certificate': 'Save witness starts/crews/receipts, replay all16cases through normal start legality, audit resources and zero deadline violations',
            'not_allowed': 'No model-guided deadlines, no information-probe witness, no per-order minima across schedules, no rejection sampling or post-result adjustment',
            'optimality': 'A feasible witness does not certify minimum completion time',
        },
        'fixed': 'Three seeds630/631/632, both step0 and episode30; original task/worker networks, eligibility, WAIT gate and reward unchanged',
        'information_probes': old['information_definitions'], 'decoding': old['interventions'],
        'staging': {
            'baseline': 'Evaluate frozen decoder on all16cases and6checkpoints:96rollouts',
            'expansion': 'Only if at least2training seeds each have at least one late S2 result, expand all four information probes on every registered case/checkpoint:384additional rollouts',
            'if_not_discriminative': 'Retain96results and stop; do not tighten promises, redraw profiles or relabel a zero-TTC tie as improvement',
        },
        'mechanism_gate': {
            'primary': 'S2, normal-order quantity1 only: each seed meanTTC no worse, at least2seeds strictly better, total late-order count no increase',
            'guards': 'S0 meanTTC no worse in every seed and every load subgroup; total late-order count across all registered cases no increase',
            'robustness': 'Quantity2 is load generalisation beyond the earlier quantity1 pilot: report separately, no pooled primary claim',
            'margins': 'Report0and60minute slack separately, include every seed and both checkpoints; no checkpoint reselection',
            'secondary': 'Urgent response and reward also reported; they do not replace the predeclared TTC gate',
            'next_stage': 'Passing a rule-probe gate does not prove learnability and does not automatically start training',
        },
        'budget': {'profiles': 4, 'cases': 16, 'witness_replay_certificates': 16,
                   'baseline_rollouts': 96, 'maximum_total_policy_rollouts': 480,
                   'new_training_episodes': 0, 'optimizer_steps': 0},
        'limitations': 'Template-derived synthetic controlled stress cases; prior ceiling diagnosis motivated this new cohort, not a blind final industrial test',
    }
    root.mkdir(parents=True)
    shutil.copytree(previous/'source'/'factory_worker', root/'source'/'factory_worker')
    for name in ('delivery_stress_data.py', 'audit_delivery_stress.py', 'test_delivery_stress.py'):
        shutil.copy2(Path(__file__).parent/name, root/'source'/'factory_worker'/name)
    atomic_json(root/'plan.json', plan)
    (root/'plan.sha256').write_text(digest(root/'plan.json'), encoding='utf-8')
    atomic_json(root/'source_manifest.json', {p.name: digest(p) for p in sorted((root/'source'/'factory_worker').glob('*.py'))})
    project = Path(old['base_bundle']).resolve().parents[3]
    launch = 'import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parent))\nsys.path.insert(1,'+repr(str(project/'_pylib'))+')\nfrom factory_worker.audit_delivery_stress import main\nmain()\n'
    (root/'source'/'launch.py').write_text(launch, encoding='utf-8')
    (root/'预登记方案.md').write_text('''# 可行交付压力工况：预登记方案

固定三个seed的训前、末回合共六个检查点，工人智能体保留。训练回合和优化器更新均为0。

1. 四个固定工况：普通订单各1件或2件，加急订单1件；加急到达为第2或第4个工作日。工人计划缺勤由29000—29003固定seed生成。
2. 每个工况只使用一条EDD＋最快工人组合的S2完整排程作见证。每个订单的交期分别设为这同一条排程的最后一件完工时刻＋0或60分钟。见证证明可行，不证明最优。
3. 每档交期配对S2缺勤与S0无缺勤；共16个实例。两者保持同一订单量、交期、释放时刻和其他资源。序列化见证在全部实例中重放，并检查资源及按期交付。
4. 先完成固定模型96条评估。至少两个训练seed出现S2延期，才展开全部四种信息探针，合计最多480条。若仍全部准时，保留结果并停止，不临时改交期或重抽实例。
5. 主分析为订单各1件的S2：各seed平均TTC不退化，至少两个seed改善，延期订单数不增加。S0按每个seed、每档订单量检查不退化；所有工况总延期订单数不增加。订单各2件作为负荷外推，单列报告。
6. 0/60分钟交期余量、全部seed、训前与末回合均报告。加急响应和回报为次要指标；规则探针通过门槛也不会自动启动训练。

本方案和源代码先写入并计算hash，再生成任何新数据；交期不使用神经网络或待测信息规则的表现。全部不利结果保留。精确定义、输入hash与预算见plan.json。
''', encoding='utf-8')
    atomic_json(root/'status.json', {'phase': 'registered_before_generation', 'new_training_episodes': 0})
    verify(root)
    print(json.dumps({'root': str(root), 'budget': plan['budget'], 'plan_sha256': digest(root/'plan.json')}))


def generate(root):
    root = Path(root); plan = verify(root)
    if (root/'ready.json').exists():
        raise ValueError('Dataset generation already complete')
    for n in ('datasets', 'witnesses', 'certificates', 'results', 'traces', 'parts'):
        (root/n).mkdir(exist_ok=True)
    bundle = read(plan['base_bundle']); certificates = []
    for profile in plan['profiles']:
        ps = profile['profile_seed']
        atomic_json(root/'status.json', {'phase': 'witness_generation', 'profile_seed': ps, 'new_training_episodes': 0})
        witness = make_profile(bundle, profile)
        dump_gz(root/'witnesses'/f'profile_{ps}_schedule.jsonl.gz', witness['records'])
        atomic_json(root/'witnesses'/f'profile_{ps}.json', {k: v for k, v in witness.items() if k not in ('records', 'instance')})
        for spec in [s for s in plan['cases'] if s['profile_seed'] == ps]:
            case, env = make_case(bundle, witness, spec['scenario'], spec['slack_minutes'], spec['data_seed'])
            atomic_json(root/'datasets'/f"case_{spec['scenario']}_{spec['data_seed']}.json", case)
            cert = {'data_seed': spec['data_seed'], 'scenario': spec['scenario'], **case['feasible_witness'],
                    'witness_profile_seed': ps, 'source_schedule_path': f'witnesses/profile_{ps}_schedule.jsonl.gz'}
            atomic_json(root/'certificates'/f"case_{spec['data_seed']}.json", cert); certificates.append(cert)
    manifest = {p.name: digest(p) for p in sorted((root/'datasets').glob('*.json'))}
    atomic_json(root/'dataset_manifest.json', manifest)
    ready = {'passed': len(certificates) == 16 and all(c['resource_audit']['valid'] and not c['delivery']['deadline_violation_count'] for c in certificates),
             'witness_certificates': len(certificates), 'all_same_promises_within_absence_pair': True,
             'generated_after_registration': True, 'plan_sha256': digest(root/'plan.json'), 'new_training_episodes': 0}
    for prof in plan['profiles']:
        for margin in (0., 60.):
            specs = [c for c in plan['cases'] if c['profile_seed'] == prof['profile_seed'] and c['slack_minutes'] == margin]
            a, b = [read(root/'datasets'/f"case_{s['scenario']}_{s['data_seed']}.json") for s in specs]
            if a['orders'] != b['orders']:
                raise ValueError('Absence pair promises differ')
            ia, ib = a['instance'], b['instance']
            from copy import deepcopy
            ia = deepcopy(ia)
            for w in ia['workers']: w['unavailable'] = []
            if ia != ib:
                raise ValueError('Absence pair has another resource change')
    if not ready['passed']:
        raise ValueError('Witness preflight failed')
    atomic_json(root/'ready.json', ready)
    atomic_json(root/'status.json', {'phase': 'ready_for_baseline', 'new_training_episodes': 0})
    print(json.dumps(ready))


def load_cases(root, plan):
    root = Path(root); manifest = read(root/'dataset_manifest.json')
    out = []
    for spec in plan['cases']:
        name = f"case_{spec['scenario']}_{spec['data_seed']}.json"
        if digest(root/'datasets'/name) != manifest[name]:
            raise ValueError('Stress case changed')
        out.append((spec, read(root/'datasets'/name)))
    return out


def run(root, phase, index):
    root = Path(root); plan = verify(root)
    if not read(root/'ready.json')['passed']:
        raise ValueError('Witness preflight not passed')
    if phase == 'probes' and not read(root/'screening.json')['expand_all_registered_probes']:
        raise ValueError('Baseline screen did not authorize probe expansion')
    torch = torch_runtime()
    from .policy import WorkerCooperativePolicy
    spec = plan['models'][index]
    model = WorkerCooperativePolicy(20, 12, 22)
    model.load_state_dict(torch.load(spec['path'], map_location='cpu', weights_only=False)['state_dict'])
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    before = fingerprint(model.state_dict())
    modes = ('frozen',) if phase == 'baseline' else MODES[1:]
    completed = 0
    with torch.inference_mode():
        from .order_environment import OrderDeliveryEnv
        for cs, case in load_cases(root, plan):
            for mode in modes:
                uid = f"s{spec['seed']}_e{spec['step']}_d{cs['data_seed']}_{mode}"
                atomic_json(root/f'{phase}_worker_{index}_status.json', {'phase': phase, 'seed': spec['seed'], 'step': spec['step'],
                            'case': cs['data_seed'], 'mode': mode, 'completed': completed, 'total': 16*len(modes), 'new_training_episodes': 0})
                target = root/'results'/f'{uid}.json'
                if not target.exists():
                    env = OrderDeliveryEnv(case['instance'], case['orders'])
                    result, _, _ = finish(env, model, mode=mode, case=case)
                    row = {**cs, 'seed': spec['seed'], 'step': spec['step'], 'mode': mode, **result}
                    atomic_json(target, row)
                    dump_gz(root/'traces'/f'{uid}_schedule.jsonl.gz', env.records)
                completed += 1
                print(json.dumps({'phase': phase, 'completed': completed, 'seed': spec['seed'], 'step': spec['step'], 'case': cs['data_seed'], 'mode': mode}), flush=True)
    if fingerprint(model.state_dict()) != before:
        raise ValueError('In-memory parameters changed')
    verify(root)
    atomic_json(root/'parts'/f'{phase}_{index}.json', {'completed': completed, 'formal_model_unchanged': True,
                'new_training_episodes': 0, 'optimizer_steps': 0})
    atomic_json(root/f'{phase}_worker_{index}_status.json', {'phase': 'complete', 'completed': completed, 'new_training_episodes': 0})


def result_rows(root):
    return [read(p) for p in sorted((Path(root)/'results').glob('*.json'))]


def screen(root):
    root = Path(root); verify(root)
    parts = [read(root/'parts'/f'baseline_{i}.json') for i in range(6)]
    rows = [r for r in result_rows(root) if r['mode'] == 'frozen']
    if sum(p['completed'] for p in parts) != 96 or len(rows) != 96:
        raise ValueError('Baseline coverage incomplete')
    late = {str(s): sum(r['delivery']['deadline_violation_count'] > 0 for r in rows if r['seed'] == s and r['scenario'] == 'S2')
            for s in (630, 631, 632)}
    expand = sum(n > 0 for n in late.values()) >= 2
    output = {'baseline_rollouts': 96, 'S2_late_results_by_seed': late, 'expand_all_registered_probes': expand,
              'cases_discarded': 0, 'promises_changed': False, 'new_training_episodes': 0}
    atomic_json(root/'screening.json', output)
    atomic_json(root/'status.json', {'phase': 'ready_for_probes' if expand else 'complete_without_expansion', 'new_training_episodes': 0})
    print(json.dumps(output))


def ttc(r): return r['delivery']['weighted_tardiness_minutes']


def aggregate(rows):
    return {'n': len(rows), 'TTC': mean(ttc(r) for r in rows),
            'on_time_rate': mean(r['delivery']['on_time_rate'] for r in rows),
            'late_orders': sum(r['delivery']['deadline_violation_count'] for r in rows),
            'rush': mean(r['delivery']['expedite_response_minutes'] for r in rows)}


def analyze(root):
    root = Path(root); plan = verify(root); screening = read(root/'screening.json')
    load_cases(root, plan)
    expanded = screening['expand_all_registered_probes']
    modes = MODES if expanded else ('frozen',)
    for phase in (('baseline', 'probes') if expanded else ('baseline',)):
        for ix in range(6):
            if read(root/'parts'/f'{phase}_{ix}.json')['new_training_episodes']:
                raise ValueError('Unexpected training')
    rows = result_rows(root); expected = 480 if expanded else 96
    if len(rows) != expected or not all(r['resource_valid'] for r in rows):
        raise ValueError('Coverage or resource check incomplete')
    baseline = {(r['seed'], r['step'], r['data_seed']): r for r in rows if r['mode'] == 'frozen'}
    groups = {}; paired = {}; gates = {}
    for q in (1, 2):
        for scenario in ('S2', 'S0'):
            for margin in (0., 60.):
                key = f'q{q}_{scenario}_m{int(margin)}'
                groups[key] = {mode: aggregate([r for r in rows if r['mode'] == mode and r['normal_order_quantity'] == q and r['scenario'] == scenario and r['slack_minutes'] == margin]) for mode in modes}
    for mode in modes:
        subset = [r for r in rows if r['mode'] == mode]
        per = {}
        for seed in (630, 631, 632):
            per[str(seed)] = {}
            for q in (1, 2):
                for scenario in ('S2', 'S0'):
                    g = [r for r in subset if r['seed'] == seed and r['normal_order_quantity'] == q and r['scenario'] == scenario]
                    d = [ttc(r)-ttc(baseline[(r['seed'], r['step'], r['data_seed'])]) for r in g]
                    per[str(seed)][f'q{q}_{scenario}'] = {'mean_TTC_delta': mean(d),
                        'TTC_wins_losses_ties': [sum(v < -1e-8 for v in d), sum(v > 1e-8 for v in d), sum(abs(v) <= 1e-8 for v in d)],
                        'late_order_delta': sum(r['delivery']['deadline_violation_count']-baseline[(r['seed'], r['step'], r['data_seed'])]['delivery']['deadline_violation_count'] for r in g)}
        paired[mode] = per
        primary = [per[str(s)]['q1_S2'] for s in (630, 631, 632)]
        gates[mode] = {
            'primary_no_seed_TTC_worse': all(d['mean_TTC_delta'] <= 1e-8 for d in primary),
            'primary_two_seed_TTC_better': sum(d['mean_TTC_delta'] < -1e-8 for d in primary) >= 2,
            'primary_late_orders_not_increased': sum(d['late_order_delta'] for d in primary) <= 0,
            'S0_no_seed_load_TTC_worse': all(per[str(s)][f'q{q}_S0']['mean_TTC_delta'] <= 1e-8 for s in (630, 631, 632) for q in (1, 2)),
            'all_late_orders_not_increased': sum(r['delivery']['deadline_violation_count'] for r in subset) <= sum(r['delivery']['deadline_violation_count'] for r in baseline.values()),
        }
        gates[mode]['passed'] = all(gates[mode].values())
    calendar = []
    if expanded:
        ignore = {(r['seed'], r['step'], r['data_seed']): r for r in rows if r['mode'] == 'ignore_absence'}
        for r in rows:
            if r['mode'] != 'calendar': continue
            b = ignore[(r['seed'], r['step'], r['data_seed'])]
            calendar.append({k: r[k] for k in ('seed', 'step', 'data_seed', 'scenario', 'normal_order_quantity', 'slack_minutes')}
                            | {'TTC_delta': ttc(r)-ttc(b), 'rush_delta': r['delivery']['expedite_response_minutes']-b['delivery']['expedite_response_minutes'],
                               'same_schedule': r['schedule_sha256'] == b['schedule_sha256']})
        if any(not r['same_schedule'] for r in calendar if r['scenario'] == 'S0'):
            raise ValueError('S0 calendar information control failed')
    complete = {'policy_rollouts': len(rows), 'witness_certificates': 16, 'all_resources_valid': True,
                'new_training_episodes': 0, 'optimizer_steps': 0, 'formal_models_unchanged': True,
                'probes_expanded': expanded, 'cases_dropped': 0}
    analysis = {'integrity': complete, 'screening': screening, 'groups': groups, 'paired_per_seed': paired,
                'predeclared_gates': gates, 'calendar_increment': calendar,
                'quantity2_is_load_generalisation': True, 'trained_augmented_network': False}
    atomic_json(root/'analysis.json', analysis)
    atomic_json(root/'complete.json', complete)
    atomic_json(root/'status.json', {'phase': 'complete', 'policy_rollouts': len(rows), 'new_training_episodes': 0})
    labels = {'frozen': '固定模型', 'remaining': '剩余工作量', 'downstream': '下游工作量', 'calendar': '人员日历余裕度', 'ignore_absence': '余裕度忽略缺勤项'}
    text = ['# 可行交付压力下的信息机制验证', '',
            f"完成{len(rows)}条固定模型排程；16个实例均有保存并重放验证的零拖期见证。未新增训练回合或优化器更新，正式模型与原实例hash未变。", '',
            '交期先按登记规则从同一条EDD＋最快工人组合S2见证设定，余量0/60分钟。S0/S2共用交期和释放时点，只有计划缺勤不同。见证证明可行，不证明最优；未按神经模型或待测信息规则调整交期。', '',
            f"固定模型筛查：三个seed的S2延期结果数为{screening['S2_late_results_by_seed']}；是否按预登记规则展开全部探针：{expanded}。全部实例保留，没有重抽或回改交期。", '',
            '## 主分析：普通订单各1件', '',
            '每个表格格子含三个seed×训前/末回合×两个到达/缺勤配置，共12条排程。场景仍为模板派生仿真。', '',
            '|工况/交期余量|任务策略|平均TTC/分钟|准时订单率|延期订单数|平均加急响应/分钟|', '|---|---|---:|---:|---:|---:|']
    for q in (1, 2):
        if q == 2:
            text += ['', '## 负荷外推：普通订单各2件', '',
                     '此组超出前期每个普通订单1件的试训负荷，单独报告，不能替代主分析通过。', '',
                     '|工况/交期余量|任务策略|平均TTC/分钟|准时订单率|延期订单数|平均加急响应/分钟|', '|---|---|---:|---:|---:|---:|']
        for scenario in ('S2', 'S0'):
            for margin in (0, 60):
                for mode in modes:
                    d = groups[f'q{q}_{scenario}_m{margin}'][mode]
                    text.append(f"|{scenario}/+{margin}分钟|{labels[mode]}|{d['TTC']:.3f}|{d['on_time_rate']:.1%}|{d['late_orders']}|{d['rush']:.3f}|")
    text += ['', '## 预登记门槛与seed方向', '',
             '主分析须各seed平均TTC不退化、至少两个seed改善、主分析延期订单数不增加；S0按每个seed和负荷检查TTC不退化，所有实例总延期订单数不增加。加急响应为次要指标，不替代TTC门槛。', '',
             '|探针|seed630主分析TTC变化|seed631|seed632|是否通过|', '|---|---:|---:|---:|---|']
    for mode in modes:
        values = [paired[mode][str(s)]['q1_S2']['mean_TTC_delta'] for s in (630, 631, 632)]
        state = '对照' if mode == 'frozen' else ('通过' if gates[mode]['passed'] else '未通过')
        text.append('|'+labels[mode]+'|'+'|'.join(f'{v:+.3f}' for v in values)+'|'+state+'|')
    if calendar:
        text += ['', '## 缺勤日历项的独立增量', '']
        for q in (1, 2):
            g = [r for r in calendar if r['scenario'] == 'S2' and r['normal_order_quantity'] == q]
            text.append(f"普通订单各{q}件：保留日历项相对忽略日历项，平均TTC变化{mean(r['TTC_delta'] for r in g):+.3f}分钟，加急响应变化{mean(r['rush_delta'] for r in g):+.3f}分钟。")
        text += ['S0上日历保留/忽略对照排程hash全部一致。移除日历项只作用于新增探针，原环境掩码和工人输入仍使用已知缺勤信息。']
    text += ['', '## 解释边界', '',
             '三个训练seed共享这些工况，重复的交期余量和两个检查点不是独立工业样本。所有逐seed、逐实例、端点和不利结果保存在results与analysis.json。',
             '这里比较的是固定规则如何使用信息，未训练增加输入后的任务网络。规则探针的改善不能直接称为智能体已学会改善，未自动启动任何短训。只有主分析与保护条件通过，才有理由设计下一步单因素可学性验证；负荷外推和次要指标不能替代主分析门槛。', '']
    report = root/'可行交期压力验证报告.md'; report.write_text('\n'.join(text), encoding='utf-8')
    print(json.dumps({'complete': complete, 'screening': screening, 'gates': gates, 'report': str(report)}, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('prepare'); q.add_argument('previous'); q.add_argument('root')
    for name in ('generate', 'screen', 'analyze'):
        q = sub.add_parser(name); q.add_argument('root')
    q = sub.add_parser('run'); q.add_argument('root'); q.add_argument('phase', choices=('baseline', 'probes')); q.add_argument('--model-index', type=int, choices=range(6), required=True)
    a = p.parse_args()
    if a.command == 'prepare': prepare(a.previous, a.root)
    else:
        try:
            if a.command == 'run': run(a.root, a.phase, a.model_index)
            elif a.command == 'generate': generate(a.root)
            elif a.command == 'screen': screen(a.root)
            else: analyze(a.root)
        except Exception:
            root = Path(a.root)
            (root/f"failure_{getattr(a, 'phase', a.command)}_{getattr(a, 'model_index', 'main')}.txt").write_text(traceback.format_exc(), encoding='utf-8')
            raise


if __name__ == '__main__': main()
