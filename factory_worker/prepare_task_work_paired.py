"""Register a matched work-input learning pilot; this module cannot train.

Train/validation cases can be materialised here. Test specifications are frozen
but no test generator or policy-performance selection is run by preparation.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import shutil

from .atomic_io import atomic_json
from .paired_common import digest, fingerprint, save_checkpoint
from .runner import torch_runtime
from .delivery_stress_data import make_profile, make_case
from .audit_task_work_update import verify as verify_update_evidence


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def split_specs(day_minutes=480):
    # Sampling without replacement prevents the homogeneous S0 cases from
    # becoming exact copies across splits merely under a new profile seed.
    jitters = random.Random(73101).sample(range(240), 25)
    profiles = {'train': [], 'validation': [], 'test': []}
    offset = 0
    for split, seeds in [('train', range(51000, 51015)), ('validation', range(52000, 52004)),
                         ('test', [53000, 53001, 53002, 53003, 53100, 53101])]:
        for i, seed in enumerate(seeds):
            arrival_day = 2 if i % 2 == 0 else 4
            profiles[split].append({'profile_seed': seed,
                'normal_order_quantity': 2 if split == 'test' and seed >= 53100 else 1,
                'urgent_arrival_day': arrival_day, 'release_jitter_minutes': jitters[offset],
                'urgent_release_minutes': arrival_day*day_minutes+jitters[offset]})
            offset += 1
    cases = {}
    for split, first in [('train', 81000), ('validation', 82000), ('test', 83000)]:
        out = []
        for i, profile in enumerate(profiles[split]):
            margins = (0., 60.) if split == 'test' else (float((i//2) % 2)*60,)
            for margin in margins:
                for scenario in ('S2', 'S0'):
                    out.append({**profile, 'scenario': scenario, 'slack_minutes': margin,
                                'data_seed': first+len(out)})
        cases[split] = out
    random.Random(73100).shuffle(cases['train'])
    return profiles, cases


def physical_fingerprint(case):
    """No seed/provenance IDs; canonicalize micro-minute floating noise."""
    from hashlib import sha256
    def canonical(x):
        if isinstance(x, float): return round(x, 6)
        if isinstance(x, list): return [canonical(v) for v in x]
        if isinstance(x, dict): return {k: canonical(v) for k, v in x.items()}
        return x
    payload = canonical({'instance': case['instance'], 'orders': case['orders']})
    return sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def validation_key(rows):
    return tuple(sum(r['delivery'][k] for r in rows) for k in
                 ('deadline_violation_count', 'weighted_tardiness_minutes', 'expedite_response_minutes')) + (sum(r['makespan_minutes'] for r in rows),)


def select_validation(records):
    if not records: raise ValueError('No validation records')
    if any(r['episode'] not in (0, 5, 10, 15, 20, 25, 30) or len(r['key']) != 4 for r in records):
        raise ValueError('Validation record outside the registered rule')
    return min(records, key=lambda r: (tuple(r['key']), r['episode']))


def verify(root):
    root = Path(root)
    if digest(root/'protocol.json') != (root/'protocol.sha256').read_text().strip(): raise ValueError('Registered protocol changed')
    p = read(root/'protocol.json')
    for path, wanted in p['protected_artifacts'].items():
        if digest(path) != wanted: raise ValueError('Protected input changed: '+path)
    for name, wanted in read(root/'source_manifest.json').items():
        if digest(root/'source'/'factory_worker'/name) != wanted: raise ValueError('Frozen protocol source changed: '+name)
    return p


def prepare(evidence, root):
    evidence = Path(evidence).resolve(); root = Path(root).resolve()
    if root.exists(): raise ValueError('Use a new registered study directory')
    evidence_plan = verify_update_evidence(evidence)
    if not read(evidence/'complete.json')['technical_gate_passed']: raise ValueError('Update/optimizer checks have not passed')
    adapter = Path(evidence_plan['parent']); adapter_plan = read(adapter/'plan.json')
    stress = Path(adapter_plan['parent']); stress_plan = read(stress/'plan.json')
    source_run = Path(stress_plan['models'][0]['path']).parents[3]
    base_bundle = stress_plan['base_bundle']; bundle = read(base_bundle)
    profiles, cases = split_specs(bundle['instance']['day_minutes'])
    protected = dict(evidence_plan['protected_artifacts'])
    protected[str(evidence/'complete.json')] = digest(evidence/'complete.json')
    protected[base_bundle] = digest(base_bundle)
    pairs = []
    for new_seed, source_seed in zip((730, 731, 732), (630, 631, 632)):
        directory = source_run/'models'/'guided_gate'/f'seed_{source_seed}'
        selection_path = directory/'selection.json'; selection = read(selection_path)
        validations = [read(p) for p in directory.glob('validation_*.json')]
        best = min(validations, key=lambda r: (tuple(r['key']), r['episode']))
        if selection['episode'] != best['episode'] or selection['key'] != best['key'] or Path(selection['checkpoint']).resolve() != Path(best['checkpoint']).resolve():
            raise ValueError('Pre-existing validation selection does not match its locked rule')
        selected = Path(selection['checkpoint'])
        protected[str(selection_path)] = digest(selection_path); protected[str(selected)] = digest(selected)
        for f in directory.glob('validation_*.json'): protected[str(f)] = digest(f)
        pairs.append({'training_seed': new_seed, 'source_training_seed': source_seed,
                      'source_episode': selection['episode'], 'source_checkpoint': str(selected),
                      'source_checkpoint_sha256': digest(selected), 'source_selection': str(selection_path),
                      'source_validation_key': selection['key']})
    protocol = {'title': '单厂房任务头绝对剩余工作量：配对短训预登记', 'date': '2026-11-24',
        'project_root': str(Path(__file__).resolve().parents[1]), 'evidence': str(evidence),
        'hypothesis': 'A task-only absolute remaining-work input can be learned to improve delivery without changing worker inputs or task guidance',
        'arms': ['base_guided', 'task_work'], 'pairs': pairs,
        'training_seeds': [730, 731, 732], 'episodes_per_model': 30, 'models': 6, 'total_training_episodes': 180,
        'initialization': 'Use the already selected old validation checkpoints630/0,631/0,632/15, not endpoints chosen from recent stress-test performance. Each pair has identical shared weights, inherited Adam states and new RNG seed; candidate adds only zero-initialized64work parameters',
        'baseline': 'Same learned task/worker policy with guided_gate eligibility and WAIT gate; NOT the earlier unrestricted-WAIT original arm',
        'candidate': 'Same guidance and worker inputs; exactly one fixed-scale absolute-work feature in task head; no hand-coded remaining-work priority at inference',
        'PPO': {'learning_rate': .0003, 'epochs': 4, 'minibatch': 128, 'gamma': 1., 'gae_lambda': .95,
                'clip': .2, 'entropy_coefficient': .01, 'value_coefficient': .5, 'gradient_clip': .5},
        'reward': 'Unchanged R=-2*late_order_count-(total_tardiness+urgent_response)/(8*horizon); joint task/conditional-worker ratio; same full-trajectory GAE',
        'profiles': profiles, 'cases': cases, 'shared_case_order_seed': 73100, 'unique_release_jitter_seed': 73101,
        'train_scope': '30new q1 cases:15profiles, paired S2/S0, one preassigned0/60margin per profile. All six models use exactly the same case order',
        'validation': {'cases': 8, 'episodes': [0, 5, 10, 15, 20, 25, 30],
            'selection': 'Lexicographic total late-order count,TTC,urgent response,makespan over the same8q1validation cases; earliest episode wins exact tie; step0 eligible',
            'retention': 'All7checkpoints, complete training/validation curves and every seed retained; always report step0, selected and episode30'},
        'independent_test': {'cases': 24, 'primary_q1': 16, 'load_generalisation_q2': 8,
            'generation_gate': 'Do not materialise or evaluate test cases until all6models finish30episodes and a hashed selection_lock.json records all6validation-only choices',
            'checkpoint_labels': ['step0', 'selected', 'last'], 'rules': ['normal_first', 'edd', 'rush_first'],
            'maximum_logical_results': 504, 'evaluation': 'One deterministic greedy rollout per case/checkpoint/rule; never best-of-many schedules. Deduplicate identical checkpoint labels only while retaining all logical results'},
        'data_construction': 'Use one EDD/fastest S2joint witness per fixed profile; each order due=its completion in that same witness+registered margin. S0 removes absences only, sharing all promises/releases/resources. Release jitter fixed without replacement before any outcomes; every prepared case has a persisted replayed zero-tardiness witness',
        'split_independence': 'Profile IDs and case IDs disjoint; core instance/order fingerprints checked without IDs at1e-6precision. On collision stop, do not redraw based on model outcomes. Synthetic same-route scenarios, not independent industrial batches',
        'learning_gate': {
            'primary': 'On q1/S2 selected checkpoints, candidate meanTTC no worse in every training pair and strictly lower in at least2pairs, versus both matched baseline-selected and its own step0',
            'late_orders': 'Candidate selected q1/S2 total late-order count no greater than both references',
            'S0_guard': 'Candidate selected q1/S0 meanTTC no worse in every pair than matched baseline-selected and its own step0',
            'N01_guard': 'Candidate selected q1/S2 meanN01tardiness no worse in every pair than baseline-selected; also report N02/U01, no hidden transfer of lateness'},
        'stability_gate': 'Always report episode30. On q1/S2 and q1/S0 candidate last meanTTC no worse in every pair than baseline-last and its own step0; do not hide later deterioration behind selected checkpoint',
        'generalisation_gate': 'Report q2 separately: each seed/scenario selected meanTTC no worse than baseline-selected, total late-order count no greater. q2 cannot substitute for the q1learning gate; failure restricts the scope of any gain',
        'reporting': {'metrics': ['TTC', 'late_order_count', 'on_time_rate', 'N01_N02_U01_tardiness', 'urgent_response', 'makespan', 'paired_wins_losses_ties'],
            'training_diagnostics': ['task/worker/joint_probability_replay_error', 'gradient_norm', 'work_column_norm_and_Adam_step', 'task_worker_critic_delta_norms', 'effective_task_and_crew_choices', 'voluntary_waits'],
            'uncertainty': 'Show all3training-pair differences and range; descriptive two-level paired bootstrap over3pairs and primary-test profile blocks,10000resamples,seed13730. Keep both scenarios/margins/checkpoints paired; no significance claim from3warm-started pairs',
            'claim_scope': 'Only passing learning+stability+generalisation and full resource/coverage gates supports planning longer training, not automatic launch or a claim of superiority over all schedulers'},
        'failure_policy': 'No performance-based early stopping or extra episodes. Stop an arm on resource/probability/nonfinite/horizon errors, retain failure and all prior results; incomplete pairs cannot pass. No seed replacement, deadline edits or test-driven checkpoint selection',
        'budget_counts': {'training_episodes': 180, 'validation_logical_results': 336, 'test_max_logical_results': 504},
        'base_bundle': base_bundle, 'protected_artifacts': protected,
        'training_started_at_registration': False, 'training_runner_integrated_at_registration': False}
    root.mkdir(parents=True)
    shutil.copytree(evidence/'source'/'factory_worker', root/'source'/'factory_worker')
    for name in ('prepare_task_work_paired.py', 'delivery_stress_data.py', 'test_task_work_registration.py'):
        shutil.copy2(Path(__file__).parent/name, root/'source'/'factory_worker'/name)
    atomic_json(root/'protocol.json', protocol); (root/'protocol.sha256').write_text(digest(root/'protocol.json'), encoding='utf-8')
    atomic_json(root/'source_manifest.json', {p.name: digest(p) for p in sorted((root/'source'/'factory_worker').glob('*.py'))})
    launch = (evidence/'source'/'launch.py').read_text(encoding='utf-8').replace('factory_worker.audit_task_work_update', 'factory_worker.prepare_task_work_paired')
    (root/'source'/'launch.py').write_text(launch, encoding='utf-8')
    for d in ('initial', 'datasets', 'witnesses', 'preflight'): (root/d).mkdir()
    atomic_json(root/'status.json', {'phase': 'registered_not_started', 'completed_training_episodes': 0, 'training_started': False, 'total_training_episodes': 180})
    write_human_protocol(root, protocol)
    verify(root); print(json.dumps({'root': str(root), 'episodes': 180, 'seeds': [730,731,732], 'training_started': False}))


def write_human_protocol(root, p):
    text = ['# 任务头绝对剩余工作量：配对短训预登记', '',
        '已登记方案；本轮不训练。所有参数、seed、数据划分、验证/选模与判定规则在生成新数据前冻结，精确定义见protocol.json及其hash。', '',
        '|项目|固定方案|', '|---|---|',
        '|比较|base_guided原候选 vs task_work新增任务专用绝对剩余工作量；两边都保留EDD候选、等待门控和工人头|',
        '|预算|每版3个新训练seed，各30回合；6模型，共180回合|',
        '|新seed|730、731、732；各自两版使用同一初始采样seed|',
        '|初始模型|按既有旧验证集选模：630/0、631/0、632/15；不按近期压力测试挑选|',
        '|训练数据|30个新q1实例，15个新缺勤配置×S2/S0配对；两版/全部seed共享固定顺序|',
        '|固定验证|8个新q1实例；第0、5、10、15、20、25、30回合|',
        '|选模|延期订单数→TTC→加急响应→makespan；相同成绩取更早回合；step0可被选中|',
        '|报告端点|step0、验证集选中、第30回合；全部模型和曲线保留|',
        '|独立测试|24个新实例：16个q1主分析、8个q2负荷外推；规格现在冻结，训练与选模锁定后才生成|', '',
        '## 初始化和数据独立性', '',
        '旧参数权重、Adam动量/二阶矩/计数在每对中完全相同，新增64参数为零并独立冷启动。它是三个成对的warm-start微调，不是从零训练的独立复现。两版只改变任务头是否有新输入，不改变奖励、原PPO参数、工人输入或解码规则。', '',
        '新工况使用单条EDD/最快组合S2完整排程作见证，交期为同一见证中每单完工时刻＋0或60分钟。S0/S2共享交期和释放时刻；预先固定的不重复到达抖动避免S0仅换seed却复制同一实例。仍是同一模板派生仿真，不视为独立工业批次。', '',
        '## 预登记判定', '',
        '1. 学习门槛：q1/S2中，新输入版选中模型对基线选中模型、对自身step0，各seed平均TTC均不退化且至少两个seed改善；总延期订单数不增加。',
        '2. 保护项：q1/S0各seed不退化；q1/S2的N01平均拖期各seed不高于基线选中模型，另列N02/U01，防止将延期转移到N01。',
        '3. 稳定性：第30回合在q1/S2、S0中各seed不劣于基线末回合及自身step0；选中较早回合不能掩盖后期退化。',
        '4. q2负荷外推单列，各seed/工况不退化、总延期订单数不增加。不能用q2收益替代q1学习门槛。',
        '5. 公开三对差值和范围；按训练对和测试profile整块进行固定10000次描述性bootstrap，不把重复余量/场景当独立训练seed。', '',
        '独立测试只有在六个模型完成30回合、六份验证选模写入带hash的selection_lock.json后才能生成或评估。所有失败和不利结果保留，不追加回合、不重抽seed、不回改交期。', '',
        '本轮只做登记、训练/验证数据准备和初始化核验，不启动180回合；训练器接入及恢复检查仍需在实际执行前完成。', '']
    (Path(root)/'配对短训预登记方案.md').write_text('\n'.join(text), encoding='utf-8')


def prepare_initial(root):
    root = Path(root); p = verify(root); t = torch_runtime()
    from .policy import WorkerCooperativePolicy
    from .task_work_policy import migrate_legacy
    from .task_work_optimizer import (LEGACY_ORDER, restore_legacy_adam, migrate_adam, mapped_name,
                                     optimizer_by_name, make_task_work_checkpoint, load_task_work_checkpoint, LEGACY_NAMES)
    from .masked_delivery import sample_masked
    from .task_work_cache import sample_task_work, replay_task_work
    from .order_environment import OrderDeliveryEnv
    diagnostic = read(read(Path(p['evidence'])/'plan.json')['case']['path'])
    records = []
    for pair in p['pairs']:
        target = root/'initial'/f"pair_{pair['training_seed']}"
        target.mkdir()
        ck = t.load(pair['source_checkpoint'], map_location='cpu', weights_only=False)
        with t.random.fork_rng(devices=[]):
            old = WorkerCooperativePolicy(20,12,22); old.load_state_dict(ck['state_dict']); old.eval()
            oldopt = restore_legacy_adam(old, ck, certified_order=LEGACY_ORDER)
            new = migrate_legacy(old); new.eval(); newopt = migrate_adam(old, oldopt, new)
            t.manual_seed(pair['training_seed']); fresh_rng = t.get_rng_state().clone()
            fresh_python = random.Random(pair['training_seed']).getstate()
            base = {'schema': 'legacy_order_20_12_22_v1', 'arm': 'base_guided', 'episode': 0,
                    'state_dict': old.state_dict(), 'optimizer': oldopt.state_dict(),
                    'optimizer_param_names': [list(LEGACY_NAMES)], 'torch_rng': fresh_rng, 'python_rng': fresh_python, 'source': pair}
            candidate = make_task_work_checkpoint(new,newopt,source=pair,torch_rng=fresh_rng,python_rng=fresh_python)
            save_checkpoint(target/'base_guided.pt',base); save_checkpoint(target/'task_work.pt',candidate)
            aa=optimizer_by_name(old,oldopt);bb=optimizer_by_name(new,newopt)
            assert all(fingerprint(v)==fingerprint(bb['state'][mapped_name(n)]) for n,v in aa['state'].items())
            assert bb['state']['task_actor.work_weight']=={}
            env=OrderDeliveryEnv(diagnostic['instance'],diagnostic['orders']);env.advance();ds=[]
            for _ in range(16):
                state=t.get_rng_state().clone();a=sample_masked(old,env,version='guided_gate');after=t.get_rng_state().clone()
                t.set_rng_state(state);b=sample_task_work(new,env);ds.append(b)
                for key in ('task_id','worker_ids','old_log_probability','old_task_log_probability','old_crew_log_probability','old_value'):
                    assert getattr(a,key)==getattr(b,key)
                assert t.equal(after,t.get_rng_state())
            replay=replay_task_work(new,ds)
            reloaded,reloaded_opt=load_task_work_checkpoint(t.load(target/'task_work.pt',map_location='cpu',weights_only=False))
            assert fingerprint(reloaded.state_dict())==fingerprint(new.state_dict())
            assert fingerprint(reloaded_opt.state_dict())==fingerprint(newopt.state_dict())
            records.append({**pair,'same_shared_weights':True,'same_old_Adam_state':True,'new_column_zero_and_cold':True,
                            'new_RNG_seed_paired':True,'stochastic_parity_checks':16,'replay':replay,
                            'checkpoint_roundtrip_exact':True,'optimizer_steps':0})
    atomic_json(root/'initial_manifest.json',{str(f.relative_to(root)).replace('\\','/'):digest(f) for f in sorted((root/'initial').glob('*/*.pt'))})
    atomic_json(root/'preflight'/'initial_pairs.json',{'passed':True,'pairs':records,'formal_training_episodes':0,'optimizer_steps':0})
    print(json.dumps({'initial_pairs_prepared':3,'stochastic_checks':48,'optimizer_steps':0}))


def prepare_data(root):
    root=Path(root);p=verify(root);bundle=read(p['base_bundle']);manifest=[];semantic=set()
    for split in ('train','validation'):
        directory=root/'datasets'/split;directory.mkdir()
        witnesses=root/'witnesses'/split;witnesses.mkdir()
        for profile in p['profiles'][split]:
            atomic_json(root/'status.json',{'phase':'preparing_train_validation_not_started','split':split,'profile_seed':profile['profile_seed'],'prepared_cases':len(manifest),'total_cases':38,'completed_training_episodes':0,'training_started':False})
            witness=make_profile(bundle,profile)
            import gzip
            with gzip.open(witnesses/f"profile_{profile['profile_seed']}_schedule.jsonl.gz",'wt',encoding='utf-8',compresslevel=3) as f:
                for row in witness['records']:f.write(json.dumps(row,ensure_ascii=False)+'\n')
            for spec in [c for c in p['cases'][split] if c['profile_seed']==profile['profile_seed']]:
                case,_=make_case(bundle,witness,spec['scenario'],spec['slack_minutes'],spec['data_seed'])
                case['assumptions']['efficiency']='S0/S2 here use duration_factor1.0 for every worker; no measured heterogeneity is claimed'
                case['assumptions']['arrival_jitter']='Fixed integer-minute offset registered before data generation, independent of model performance'
                h=physical_fingerprint(case)
                if h in semantic:raise ValueError('Duplicate physical case; stop without resampling')
                semantic.add(h);path=directory/f"case_{spec['scenario']}_{spec['data_seed']}.json";atomic_json(path,case)
                manifest.append({**spec,'split':split,'path':str(path.resolve()),'sha256':digest(path),'physical_sha256':h})
            print(json.dumps({'prepared_cases':len(manifest),'profile_seed':profile['profile_seed']}),flush=True)
    atomic_json(root/'dataset_manifest.json',manifest)
    atomic_json(root/'preflight'/'data.json',{'passed':len(manifest)==38,'train_cases':30,'validation_cases':8,'core_fingerprints_unique':len(semantic)==38,'test_materialised':False,'all_cases_witness_feasible':True})
    verify(root)
    initial=read(root/'preflight'/'initial_pairs.json') if (root/'preflight'/'initial_pairs.json').exists() else {'passed':False}
    atomic_json(root/'preparation.json',{'protocol_registered':True,'initial_pairs_verified':initial['passed'],'train_validation_cases_prepared':38,
                'test_specs_locked':24,'test_materialised':False,'training_started':False,'completed_training_episodes':0,
                'training_runner_integrated':False,'execution_ready':False,'remaining_before_execution':['Integrate and verify paired training/validation/resume runner against frozen protocol']})
    atomic_json(root/'status.json',{'phase':'registered_prepared_not_started','completed_training_episodes':0,'total_training_episodes':180,'training_started':False,'test_materialised':False,'training_runner_integrated':False})
    print(json.dumps({'train':30,'validation':8,'test_materialised':False,'training_started':False}))


def main():
    q=argparse.ArgumentParser();sub=q.add_subparsers(dest='command',required=True)
    a=sub.add_parser('register');a.add_argument('evidence');a.add_argument('root')
    for name in ('prepare-initial','prepare-data','verify'):
        a=sub.add_parser(name);a.add_argument('root')
    a=q.parse_args()
    if a.command=='register':prepare(a.evidence,a.root)
    elif a.command=='prepare-initial':prepare_initial(a.root)
    elif a.command=='prepare-data':prepare_data(a.root)
    else:verify(a.root);print(json.dumps({'protocol_valid':True,'training_started':False}))


if __name__=='__main__':main()
