"""Create a new, reviewable protocol before any pilot outcome is observed."""
from pathlib import Path
import json
import shutil
import time
import candidate_common_v32 as c


def main():
    assert not (c.STAGE/'plan.json').exists(), 'Never overwrite an existing protocol'
    old=c.read(c.ROOT/'experiments/eatp_full_matched_20261112/plan.json')
    sources=['candidate_common_v32.py','candidate_policy_v32.py','train_candidate_v32.py',
             'check_candidate_v32.py','run_candidate_v32.py','report_candidate_v32.py',
             'live_candidate_v32.py','register_candidate_v32.py']
    seeds=[310,311,312]
    previous=[]
    def numbers(value,key=''):
        if isinstance(value,dict):
            for k,v in value.items():yield from numbers(v,k)
        elif isinstance(value,list):
            for v in value:yield from numbers(v,key)
        elif 'seed' in key.lower() and isinstance(value,int):yield value
    for path in (c.ROOT/'experiments').rglob('plan.json'):
        values=set(numbers(c.read(path)))
        if values.intersection(seeds+[93001,93002,94001,94002,94003,94004,94005]):previous.append(str(path))
    assert not previous,previous
    c.RESEARCH.mkdir(parents=True)
    (c.STAGE/'source').mkdir()
    for name in sources:shutil.copy2(c.ROOT/name,c.STAGE/'source'/name)
    plan=dict(registered_at=time.time(),client_date='2026-11-18',version='v32',
        purpose='Li2025-inspired algorithmic improvement, explicitly separate from exact reproduction',
        methods=list(c.ARMS),training_seeds=seeds,training_order_per_seed=['attention','original','direct_pdr','Lei'],
        models=12,episodes_per_model=300,total_training_episodes=3600,
        cases=old['cases'],validation_seeds=[93001,93002],test_seeds=list(range(94001,94006)),
        validation_every=100,selection_start=200,
        selection='Minimum fixed development TTC at episodes 200 or 300; earlier checkpoint breaks exact ties. Also report final episode 300.',
        test_opening='After all 12 models and their checkpoint references are fixed',
        uncertainty='Paired wins and differences per instance, six fixed conditions, all three training seeds; coarse bootstrap over training seeds',
        shared=dict(EATP='pickup_prefix, unconfirmed author interpretation',environment='frozen shared v25/v8-v10 simulator',
                    reward='EWT difference - 10 average machine idle increment',gamma=.99,gae_lambda=.95,
                    roles=['task','machine','agv'],hidden=[128,64,64],MUC=6400,batch_size=512,reuse=8,
                    lr_horizon=2000,learning_rate=[5e-5,2.5e-5,1e-5],TS_MS_AS=[5,1,5],
                    problem_refresh='after_MUC_update',max_torch_workers=1),
        original='Unchanged Gaussian weights, sigma=1, mean/learned-PDR tie decoding; frozen local reproduction',
        direct_pdr='Same actor/critic initialization as original; categorical distribution on rule+adjustment priorities; 5% valid-uniform probability mixture',
        attention='direct_pdr plus 32-dimensional shared candidate encoder, state-query attention pooling and learned per-candidate residual; same observed candidate attributes',
        Lei='Frozen local public-structure adaptation, high-level release controller, direct task/machine candidates, fixed SCTA. No weakening or edits.',
        local_choices=['Candidate softmax scale 1; uniform mixture .05 in both direct arms, included in likelihood/entropy',
                       'Attention residual MLP 96-64-1 with tanh; 32-D embedding and query; output init gain .01',
                       'Attention excludes invalid resources from context; priority normalization preserves original after-priority scope',
                       'No new graph, oracle information, reference actions, reward change, GAE change, or future-event feature'],
        hypotheses=[dict(id='H1',claim='Direct candidate likelihood improves effective decisions vs Gaussian latent weights'),
                    dict(id='H2',claim='Attention residual improves candidate-specific decisions beyond direct rule-only categoricals'),
                    dict(id='H3',claim='Improved main reduces TTC gap to the unchanged local Lei adaptation')],
        full_training_candidate_gate=dict(attention_vs_original_mean_pct_at_most=-3,
                    improved_training_seeds_at_least=2,attention_vs_Lei_mean_pct_at_most=5,
                    uses='development validation only',automatic_full_training=False,
                    meaning='Eligibility for full-budget confirmation, never proof of superiority'),
        failure_policy='Keep all seeds and outcomes. Stop on technical/integrity failure; resume exact numerical state. Never stop a model for ranking.',
        source_sha256={n:c.sha(c.ROOT/n) for n in sources},
        paper_inputs={str(p):c.sha(p) for p in [Path('C:/Users/15971/Desktop/Li 等 - 2025 - Real-Time Scheduling for Flexible Job Shop With AGVs Using Multiagent Reinforcement Learning and Eff.pdf'),
                                               Path('C:/Users/15971/Desktop/supp1-3520381.docx')]})
    c.atomic(c.STAGE/'plan.json',plan)
    c.atomic(c.STAGE/'plan_lock.json',dict(sha256=c.sha(c.STAGE/'plan.json')))
    literature=c.RESEARCH/'literature'
    literature.mkdir()
    papers=[dict(id='DAN',title='Flexible Job Shop Scheduling via Dual Attention Network-Based Reinforcement Learning',
        authors='Runqing Wang, Gang Wang, Jian Sun, Fang Deng, Jie Chen',year=2023,
        paper='https://arxiv.org/abs/2305.05119',doi='10.1109/TNNLS.2023.3306421',
        code='https://github.com/xiongjiatao/DAN',inspected_file='model/main_model.py',
        inspected_blob_sha='e33de3405a7ef92e67d5c309215d2e4cca9cc10f',
        takeaway='Candidate-specific representations and masked scoring can use more information than a global rule-weight vector.',
        transfer='Attention-based candidate scoring concept only; our implementation is not its dual graph attention architecture.'),
        dict(id='HGS',title='Learning-enabled Flexible Job-shop Scheduling for Scalable Smart Manufacturing',
        authors='Sihoon Moon, Sanghoon Lee, Kyung-Joon Park',year=2024,paper='https://arxiv.org/abs/2402.08979',
        takeaway='FJSP with AGVs uses heterogeneous relations and sequential operation, machine, vehicle decisions.',
        transfer='Stage-dependent direct selection and candidate context; full heterogeneous graph/encoder not implemented. Its makespan result is not evidence of TTC performance here.'),
        dict(id='L2D',title='Learning to Dispatch for Job Shop Scheduling via Deep Reinforcement Learning',
        authors='Cong Zhang, Wen Song, Zhiguang Cao, Jie Zhang, Puay Siew Tan, Xu Chi',year=2020,
        paper='https://papers.neurips.cc/paper/2020/hash/11958dfee29b6709f48a9ba0387a2431-Abstract.html',
        code='https://github.com/zcaicaros/L2D',
        takeaway='Learn size-independent dispatch decisions on graph-encoded candidates.',
        transfer='Variable candidate count and permutation-equivariant scoring; no graph features imported in this first controlled experiment.')]
    c.atomic(literature/'papers.json',papers)
    survey=['# Related scheduling RL: verified primary sources','',
        'Accessed 2026-11-18. Code was inspected through the connected GitHub read tool. No external code is copied into the new implementation.','']
    for p in papers:
        survey += [f'## {p["id"]}: {p["title"]}',p['paper'],p.get('code',''),'',p['takeaway'],p['transfer'],'']
    survey += ['## Mechanistic synthesis','',
        'Earlier v30/v31 evidence showed rare beneficial candidates and weak translation from latent-weight updates to discrete changes. It did not establish a code bug or universally incorrect update direction.',
        'H1 tests direct candidate actions; H2 isolates the attention residual over the same observed inputs. The fixed original reward/GAE isolates action representation from reward redesign.',
        'A 5% uniform-valid mixture is our local exploration design, not a claim from Li2025, DAN, HGS, or L2D. It is shared by both direct arms and included in recorded policy probabilities.',
        'The reviewed papers mostly optimize makespan and use different environments. None guarantees dominance over Lei on this TTC benchmark.','']
    (literature/'survey.md').write_text('\n'.join(survey),encoding='utf-8')
    protocol='''# v32: pre-registered candidate-policy improvement

User authorized explicit methodological improvements informed by related scheduling papers on 2026-11-18. The exact-reproduction branch and all old trained models remain frozen.

Four arms: original Gaussian rule weights; direct categorical rule prior; direct prior plus candidate attention residual; frozen local Lei adaptation. Three fresh training seeds 310/311/312, 300 episodes each (3600 total). The learning-rate horizon remains 2000 for all arms. All seeds and negative results are retained.

The task/machine/AGV state and candidate information, physical rules, reward, TS/MS/AS, PopArt, GAE and original PPO budget remain fixed. Categorical choice and attention are intentional method changes, not paper implementation repairs. The 5% valid-uniform mixture is included in action log probabilities during both rollout and update. Attention is permutation equivariant, masked, and uses only currently available original candidate attributes.

Six fault conditions from the frozen v25 protocol. Validation seeds 93001/93002, every 100 episodes. Choose the lower development TTC from episodes 200/300 and report episode 300 separately. Only after every model and selection is fixed, test seeds 94001..94005. No policy or hyperparameter selection on these held-out outcomes. Reserve any subsequent full-budget confirmation for new independent instances.

Report pooled and per-condition TTC, paired wins, every training-seed mean, selected and final results, and descriptive training-seed bootstrap uncertainty. Three training seeds are too few for strong uncertainty claims. Our local Lei adaptation retains its previously declared undisclosed implementation choices; it is not verified author code.

Full-budget candidate gate uses DEVELOPMENT validation only: attention improves original mean TTC at least 3%, improves at least 2/3 training seeds, and is at most 5% worse than Lei. Passing supports a larger confirmation, not a claim of dominance. Full training is not automatically launched by this bounded pilot queue.

Preflight must verify candidate mask, padding/permutation invariance, finite gradients, candidate encoder gradient flow, probability reconstruction from real rollouts, physical completion, original reward identity, frozen inference normalization, and bitwise equality of 8 continuous episodes versus 4+4 resumed training for all four arms.

Continuity: a finite persistent local controller runs serial subprocesses, retains all logs, saves exact recovery states, and publishes a read-only live dashboard. Claude /loop and OpenClaw are unavailable; no task-watching automation is created. One Torch worker at a time; Windows subprocess windows stay hidden.

Literature: see literature/survey.md. This first experiment borrows candidate scoring and staged-decision ideas; it does not claim to reproduce DAN or HGS.
'''
    (c.RESEARCH/'protocol.md').write_text(protocol,encoding='utf-8')
    (c.RESEARCH/'research-state.yaml').write_text('phase: preflight\nversion: v32\nhypotheses: [H1, H2, H3]\ntraining_started: false\ncontroller: ../run_candidate_v32.py\nfull_training_started: false\n',encoding='utf-8')
    (c.RESEARCH/'research-log.md').write_text('# Research log\n\n- 2026-11-18: Primary literature reviewed, controlled hypotheses registered before outcomes.\n- Existing v25 formal models and v29-v31 negative/diagnostic findings retained.\n',encoding='utf-8')
    (c.RESEARCH/'findings.md').write_text('# Current understanding\n\nNo new code error or TTC-improving fix has been established by v31. The current study tests an explicit action-representation and candidate-encoding improvement. No superiority is assumed.\n\nDo not repeat blind clipping or GAE sweeps. Keep fixed physical and reward semantics. Distinguish improvements from original-paper reproduction.\n',encoding='utf-8')
    (c.STAGE/'.gitignore').write_text('*\n!/.gitignore\n!/plan.json\n!/plan_lock.json\n!/source/\n!/source/**\n!/research/\n!/research/**\n',encoding='utf-8')
    print(str(c.STAGE),flush=True)


if __name__=='__main__':main()
