# -*- coding: utf-8 -*-
"""按指定动作解码口径短程训练，训练完立刻做 Table III 消融自检

为什么需要它：Table III 的 X（完整方法）与四个消融列必须用**同一套解码口径**，
论文那套是"候选上 Min-Max（式(18)） + 只对任务 PDR 权重做 sigmoid（式(16)） +
任务池含未就绪任务（SEAT 才有用）"（见 config.apply_paper_caliber）。本仓库历史
上为了救梯度把聚合换成了 'wavg'，并用硬掩码把候选限制到就绪集 —— 于是 SEAT 冗余、
w_TS 被训成 0，Table III 的 TS 列直接塌成 0。本脚本就是验证新口径能否立得住。

用法:
    python _train_caliber.py paper 60                  # 论文口径，60 episodes（冒烟）
    python _train_caliber.py legacy 60                 # 当前仓库口径（对照）
    python _train_caliber.py paper 400 --tag paper400   # 正式一点
    python _train_caliber.py paper 60 --no-save         # 只看训练，不落盘

可微归一化（SCORE_AGG='softminmax'，见 config.SCORE_AGG）：论文式(18) 的 Min-Max
是逐候选极差归一化，顶部候选恒被映到 1 ⇒ 策略头梯度死（machine 头实测 ∂logits/∂raw
中位数 2.2e-3 ≈ 0），于是'论文口径'必须靠 'wavg' 这个临时补丁才能训。'softminmax'
把 min/max 换成 log-sum-exp：值域仍是 [0,1]、argmax 与硬 Min-Max 逐候选一致
（adj 关闭时实测 100%），但梯度处处非零（machine 中位数 7.4e-2，比 minmax 高 33 倍）。

    python _train_caliber.py legacy 400 --score-agg softminmax   # 可微归一化
    python _train_caliber.py legacy 400 --score-agg softminmax --disruption
    python _train_caliber.py paper 400 --score-agg softminmax --disruption --Ag 0.05

--disruption：按论文 Section V-A 2) 开启四类扰动（新工件到达 + 机器故障 + 返工 +
模糊运输时间）再训练。论文明确"考虑扰动事件时所有方法都重新训练过"，所以要在扰动
环境下报 Fig.7 就**必须**用扰动训练出来的权重。可选 --Ag/--JRP/--jnew 落到论文的
具体参数档（默认 Ag=0.05、JRP=0.03、Jnew~randi[100,200]）。

保存的口径会写到 models_<tag>/caliber.json，_fig7_disturbance.py /
_eval_saved.py / _ablate_decode.py 会自动恢复同一套口径，避免"训练一套、评估另一套"。
"""
import sys
import os
import argparse

sys.path.insert(0, '.')
import numpy as np
import torch

import config

ap = argparse.ArgumentParser()
ap.add_argument('caliber', choices=['paper', 'legacy'])
ap.add_argument('episodes', type=int, help='训练 episode 数')
ap.add_argument('--tag', default=None, help='模型/日志目录后缀（默认 caliber_eps）')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--eval-seeds', type=int, default=4)
ap.add_argument('--score-agg', default=None, choices=['wavg', 'minmax', 'softminmax'],
                help='覆盖聚合口径：minmax=论文式(18)（梯度死）；softminmax=可微归一化'
                     '（软 Min-Max，argmax 与 minmax 一致但梯度活的）；wavg=本仓库'
                     '救梯度的旧口径（可分辨到底是谁的功劳）')
ap.add_argument('--soft-tau', type=float, default=None,
                help='softminmax 的温度 τ（默认为 config.SOFT_NORM_TAU=%.2f）；'
                     'τ 越小越贴近论文式(18)、τ 越大梯度越活' % config.SOFT_NORM_TAU)
ap.add_argument('--entropy-coef', type=float, default=None,
                help='策略熵系数 σ（默认为 config.ENTROPY_COEF=%.3f）。论文式(21) 本身就'
                     '带 σ·S[π] 这一项，本仓库一直取 0；实测取 0 时策略会塌缩成一条'
                     '固定规则（三个头 raw 被推到 −7~−37，除主项外 sigmoid≈0），'
                     'Table III 的 Sigmoid 列因此失真。建议 0.01。' % config.ENTROPY_COEF)
ap.add_argument('--eval-every', type=int, default=0,
                help='每 N 个 episode 在留出集上做一次确定性评估（0=不做）。开了就会把'
                     '**历史最优**的权重另存到 models_<tag>/best/（论文："从收敛阶段挑'
                     '最优 DNN"）。只存最后一个 episode 的权重实测风险很大：本轮 650 ep'
                     '的最后一个恰是全程最差（22854 vs 中途最优 11874）。')
ap.add_argument('--best-seeds', type=int, default=4,
                help='--eval-every 用几个留出实例评估（默认 4；越大选点越稳、越慢）')
ap.add_argument('--best-seed-base', type=int, default=None,
                help='周期评估的实例种子起点（默认直接用 EVAL_SEEDS 的前几个）。'
                     '**建议给一个与 EVAL_SEEDS 不同的起点**（如 11000）：否则"挑最优"'
                     '与"报表"用的是同一批实例，报出去的 SP 会被选点高估。')
ap.add_argument('--sigmoid-scope', default=None, choices=['all', 'task_only'],
                help='覆盖 sigmoid 作用范围：task_only=论文式(16)')
ap.add_argument('--ready-only', type=int, default=None, choices=[0, 1],
                help='覆盖候选集口径：1=硬掩码只留可立即取料的任务（SEAT 变冗余、'
                     'w_TS 必被训成 0）；0=论文的候选集（含未就绪任务，SEAT 才有意义）')
ap.add_argument('--require-ready', type=int, default=None, choices=[0, 1],
                help='覆盖决策点门控：1=池里没有可立即取料的任务时不算决策点（AGV '
                     '保持空闲，避免被派去干等）；0=论文口径（无就绪任务也派车）。'
                     '候选集放开 + 门控保留 = 折中口径：SEAT 有意义，又没有结构性惩罚')
ap.add_argument('--seat-mode', default=None, choices=['remaining', 'wait', 'eatp'],
                help="SEAT 列取什么量：remaining（默认，旧行为）= 整件剩余总工时，"
                     "实测表达不出'避开未就绪任务'；wait = env._job_ready_time 与当前"
                     "时刻之差，即'还要等多久才能取料'，才是论文给 SEAT 的那个量")
ap.add_argument('--load', default=None,
                help='热启动：从该模型目录加载三个 actor/critic 与状态归一化统计量。'
                     '用于"先在旧口径下训出好策略、再切到论文口径微调"，'
                     '可以避开论文口径下策略差→每轮模拟跨度长→训练慢的恶性循环')
ap.add_argument('--disruption', nargs='?', const='all', default=None,
                help='开启**扰动事件**训练（论文：考虑扰动时所有方法都重新训练）。'
                     "'all'（默认）= 新工件到达 + 机器故障 + 工件返工 + 模糊运输时间；"
                     '也可给子集，逗号分隔：breakdown,rework,transport,arrival')
ap.add_argument('--Ag', type=float, default=None, help='机器故障率 Ag（论文 0.025/0.05）')
ap.add_argument('--JRP', type=float, default=None, help='返工率 JRP（论文 0.03/0.06）')
ap.add_argument('--jnew', type=int, default=None,
                help='新工件数（论文 100/150/200）；不给则每个实例 randi[100,200]')
ap.add_argument('--stratify', type=str, default='table4',
                choices=['table4', 'u', 'off'],
                help='训练工况分层方式：table4 = 论文 Table IV 的 12 格 (Jnew,DDTH,U) '
                     '按 epoch 轮转（默认，使训练分布 == 评估分布）；u = 只在 U 上轮转；'
                     'off = 单一工况（历史行为，评估到别的格即为外推）')
ap.add_argument('--snapshot-every', type=int, default=0,
                help='每 N 个 episode 存一份权重快照（models_<tag>/epN/，0=不存）。'
                     '长训练（>300 ep）建议开：本脚本只把**最后一个** episode 的权重'
                     '写成正式检查点，而实测策略中途最优、末期劣化的情况并不少见。')
ap.add_argument('--tag-suffix', default=None, help='额外的目录后缀，避免多次实验互相覆盖')
ap.add_argument('--no-save', action='store_true')
args = ap.parse_args()

TAG = args.tag or f'{args.caliber}{args.episodes}'
if args.score_agg:
    TAG += f'_{args.score_agg}'
if args.sigmoid_scope and args.sigmoid_scope != 'all':
    TAG += f'_{args.sigmoid_scope}'
if args.disruption:
    TAG += '_dis'
    if args.Ag is not None:
        TAG += f'Ag{args.Ag}'
    if args.JRP is not None:
        TAG += f'JRP{args.JRP}'
if args.tag_suffix:
    TAG += f'_{args.tag_suffix}'
config.RUN_TAG = TAG
config.MODEL_DIR = os.path.join(config.BASE_DIR, 'models_' + TAG)
config.LOG_DIR = os.path.join(config.BASE_DIR, 'logs_' + TAG)

if args.caliber == 'paper':
    cal = config.apply_paper_caliber()
else:
    cal = {k: getattr(config, k) for k in
           ['SCORE_AGG', 'SIGMOID_SCOPE', 'TASK_CANDIDATES_READY_ONLY',
            'REQUIRE_READY_TASK', 'TASK_RELEASE_MOMENT', 'BREAKDOWN_STATE']}
if args.score_agg and cal.get('SCORE_AGG') != args.score_agg:
    cal.update(config.apply_paper_caliber(score_agg=args.score_agg,
                                         sigmoid_scope=(args.sigmoid_scope
                                                        or cal['SIGMOID_SCOPE']),
                                         ready_only=cal['TASK_CANDIDATES_READY_ONLY'],
                                         require_ready=cal['REQUIRE_READY_TASK'],
                                         release_moment=cal['TASK_RELEASE_MOMENT']))
elif args.sigmoid_scope and cal.get('SIGMOID_SCOPE') != args.sigmoid_scope:
    cal.update(config.apply_paper_caliber(score_agg=cal['SCORE_AGG'],
                                         sigmoid_scope=args.sigmoid_scope,
                                         ready_only=cal['TASK_CANDIDATES_READY_ONLY'],
                                         require_ready=cal['REQUIRE_READY_TASK'],
                                         release_moment=cal['TASK_RELEASE_MOMENT']))

# 口径块之后再覆盖这两个开关：paper/legacy 两条分支都会把它们设成固定值，
# 而"候选放开 + 门控保留"的折中口径无法从预设分支直接得到。
if args.ready_only is not None:
    config.TASK_CANDIDATES_READY_ONLY = bool(args.ready_only)
    cal['TASK_CANDIDATES_READY_ONLY'] = bool(args.ready_only)
if args.require_ready is not None:
    config.REQUIRE_READY_TASK = bool(args.require_ready)
    cal['REQUIRE_READY_TASK'] = bool(args.require_ready)
if args.seat_mode is not None:
    config.SEAT_MODE = args.seat_mode
    cal['SEAT_MODE'] = args.seat_mode

if args.soft_tau is not None:
    config.SOFT_NORM_TAU = float(args.soft_tau)
if args.entropy_coef is not None:
    config.ENTROPY_COEF = float(args.entropy_coef)

# ---- 扰动事件（论文 Section V-A 2)：新工件到达 + 机器故障 + 返工 + 模糊运输时间）
# 必须在**任何 ShopEnv 构造之前**设置：env 在构造时把 config 整份拷成 self.cfg。
DIS = None
if args.disruption:
    kinds = {k.strip() for k in args.disruption.split(',') if k.strip()}
    if 'all' in kinds:
        kinds = {'arrival', 'breakdown', 'rework', 'transport'}
    DIS = config.apply_disturbance(Ag=args.Ag, JRP=args.JRP, jnew=args.jnew,
                                   breakdown='breakdown' in kinds,
                                   rework='rework' in kinds,
                                   transport='transport' in kinds)
    DIS['ENABLE_DYNAMIC_ARRIVAL'] = bool(config.ENABLE_DYNAMIC_ARRIVAL)
    DIS['kinds'] = sorted(kinds)

import train_mappo as tm          # noqa: E402  （必须在口径设置之后导入）

# ---- 训练工况分层网格（论文 Table IV 的 12 格评估网格）----
# 论文 Algorithm 3 line 28："Regenerate a new training problem PROB" ——
# 每个 epoch 重新生成随机训练问题。论文 Table IV 的评估网格是
# (Jnew, DDTH, U) = {100,150,200}×{1.5,2.0}×{0.9,0.95}。
# 训练若只覆盖单一工况，评估到其余格即为外推 ⇒ MAPPO 对工况的敏感度会被放大
# （实测 ours U 维摆幅 22.2pp vs paper 9.0pp，且方向反转）。
# 这里让训练按网格轮转，使训练分布 == 评估分布。
TABLE_IV_GRID = [(j, d, u)
                 for j in (100, 150, 200)
                 for d in (1.5, 2.0)
                 for u in (0.9, 0.95)]
if args.stratify == 'off':
    STRATIFY_GRID = None
elif args.stratify == 'table4':
    STRATIFY_GRID = TABLE_IV_GRID
elif args.stratify == 'u':          # 只在 U 上轮转（DDTH/Jnew 固定）
    j0 = args.jnew if args.jnew else 150
    d0 = 1.5
    STRATIFY_GRID = [(j0, d0, u) for u in (0.9, 0.95)]
else:
    STRATIFY_GRID = TABLE_IV_GRID
if STRATIFY_GRID:
    print(f'  {"训练工况分层":28s} = {len(STRATIFY_GRID)} 格轮转 '
          f'(Jnew,DDTH,U) = {STRATIFY_GRID[:3]} ...')
else:
    print(f'  {"训练工况分层":28s} = 关闭（单一工况）')

# 落盘用的口径记录：在 5 个解码口径项之外，把关键 PPO 超参一并记下来（复现/回溯用）。
# apply_saved_caliber 只读它认识的那几个键，多出来的键会被忽略，所以是安全的。
CAL_REC = dict(cal, SOFT_NORM_TAU=config.SOFT_NORM_TAU,
               ENTROPY_COEF=config.ENTROPY_COEF,
               ACTION_LOGIT_SCALE=tm.ACTION_LOGIT_SCALE,
               ACTION_DIST=config.ACTION_DIST,
               POPART_ENABLED=config.POPART_ENABLED,
               W_ADJ_VALUES=dict(config.W_ADJ_VALUES),
               UPDATE_EPOCHS=tm.UPDATE_EPOCHS, LR_ACTOR=tm.LR_ACTOR,
               MEMORY_SIZE=tm.MEMORY_SIZE, SEED=args.seed,
               TRAIN_STRATIFY=('off' if STRATIFY_GRID is None else
                               ('table4' if STRATIFY_GRID == TABLE_IV_GRID else 'u')))
from agent.state_action import (set_norm_training, state_norm_state_dict,  # noqa: E402
                                load_state_norm, CAND_W_DIM)
from config import EVAL_SEEDS, MEMORY_SIZE                          # noqa: E402

# ---- 选点实例集：必须与报表用的 EVAL_SEEDS **分离**，否则"挑历史最优"这一步
#      就是在报表实例上做的，等于用同一批实例既调参又报数，SP 会被系统性高估。
#      默认留出集保持不变（EVAL_SEEDS 前 N 个，与旧日志可比），
#      但强烈建议用 --best-seed-base 给一个独立种子段（如 11000）。
BEST_SEEDS = (list(range(args.best_seed_base, args.best_seed_base + args.best_seeds))
              if args.best_seed_base is not None
              else list(EVAL_SEEDS[:args.best_seeds]))
_overlap = set(BEST_SEEDS) & set(EVAL_SEEDS)
if args.eval_every and _overlap:
    print(f'  !! 警告：选点实例 {sorted(_overlap)} 与报表留出实例 EVAL_SEEDS 重叠，'
          f'报出的 SP 会被"挑最优"高估；建议加 --best-seed-base 11000\n')

tm.MODEL_DIR = config.MODEL_DIR
tm.LOG_DIR = config.LOG_DIR
tm.SCORE_AGG = config.SCORE_AGG   # 兼容仍读模块级快照的旧代码路径
tm.SIGMOID_SCOPE = config.SIGMOID_SCOPE
tm.ENTROPY_COEF = config.ENTROPY_COEF   # PPOAgent.__init__ 读的是模块级快照

print(f'=== 口径训练：{args.caliber}  episodes={args.episodes}  tag={TAG} ===')
for k, v in cal.items():
    print(f'  {k:28s} = {v}')
if config.SCORE_AGG == 'softminmax':
    print(f'  {"SOFT_NORM_TAU":28s} = {config.SOFT_NORM_TAU}   '
          f'(可微归一化：软 Min-Max，τ→0 收敛到式(18) 的硬 Min-Max)')
if DIS is None:
    print(f'  {"扰动事件":28s} = 关（无扰动口径）')
else:
    print(f'  {"扰动事件":28s} = 开  机器故障={config.DISRUPTION_MACHINE_BREAKDOWN}'
          f'(Ag={config.BREAKDOWN_LEVEL})  返工={config.DISRUPTION_REWORK}'
          f'(JRP={config.REWORK_RATE})  模糊运输={config.DISRUPTION_VARIABLE_TRANSPORT}'
          f'  新工件到达={config.ENABLE_DYNAMIC_ARRIVAL}')
    print(f'  {"  新工件数 Jnew":28s} = '
          f'{config.DYNAMIC_JOBS_MIN}~{config.DYNAMIC_JOBS_MAX}')
print(f'  {"ENTROPY_COEF σ":28s} = {config.ENTROPY_COEF}'
      f'   (论文式(21) 的熵项系数；0 时实测会塌缩成固定规则)')
print(f'  {"ALPHA_IDLE α":28s} = {config.ALPHA_IDLE}'
      f'   (论文 D(8) = 10；奖励里的机器空闲项系数)')
if args.eval_every:
    _src = ('独立选点集' if args.best_seed_base is not None else '留出集 EVAL_SEEDS(与报表重叠!)')
    print(f'  {"周期评估(挑最优)":28s} = 每 {args.eval_every} ep 用 {args.best_seeds} 个实例'
          f' [{_src}] seeds={BEST_SEEDS}，最优另存 models_<tag>/best/')
print(f'  模型目录 {os.path.relpath(config.MODEL_DIR)}   '
      f'日志目录 {os.path.relpath(config.LOG_DIR)}\n')

torch.manual_seed(args.seed)
np.random.seed(args.seed)

dims = tm.get_state_dims()
agents = {k: tm.PPOAgent(dims[k], ad, 'cpu', k)
          for k, ad in [('task', CAND_W_DIM['task']), ('machine', CAND_W_DIM['machine']),
                        ('agv', CAND_W_DIM['agv'])]}
buffers = {k: tm.RolloutBuffer() for k in agents}

# ---- 热启动（可选）----
# ⚠️ 必须在 build 状态之后再 load：_NORMS 是懒创建的，先 load 会让归一化统计量
#    被后建的 norm 覆盖，等于白加载（评估侧 _eval_saved.py:62 已踩过这个坑）。
if args.load:
    src = args.load
    for name in ('task', 'machine', 'agv'):
        for net, suffix in (('actor', 'actor'), ('critic', 'critic')):
            p = os.path.join(src, f'{name}_{suffix}.pth')
            if os.path.isfile(p):
                getattr(agents[name], net).load_state_dict(
                    torch.load(p, map_location='cpu', weights_only=True))
    pn = os.path.join(src, 'state_norm.pth')
    if os.path.isfile(pn):
        load_state_norm(torch.load(pn, map_location='cpu',
                                   weights_only=False)['norm'])
    print(f'  热启动：已从 {src} 载入三个 actor/critic 与状态归一化统计量')

hist, updates, best = [], 0, float('inf')
last_stats = {}
best_eval, best_ep = float('inf'), None


def _dump(sub):
    """存权重 + 该检查点自带的口径（否则评估时会退回 config 现值）"""
    if args.no_save:          # --no-save = 只看训练：快照/最优也不落盘
        return
    tm._save(agents, dims, subdir=sub)
    config.save_caliber(os.path.join(config.MODEL_DIR, sub), CAL_REC,
                        soft_norm_tau=config.SOFT_NORM_TAU,
                        disruption=(DIS if DIS is None else dict(DIS)), tag=TAG)


for ep in range(args.episodes):
    tm.prepare_training_episode(agents, ep, args.episodes)
    set_norm_training(True)
    # ---- 训练工况分层采样（论文 Algorithm 3 line 28："Regenerate a new training
    # problem PROB" —— 每个 epoch 重新生成随机训练问题）----
    # 论文 Table IV 的评估网格是 (Jnew, DDTH, U) = {100,150,200}×{1.5,2}×{0.9,0.95}。
    # 若训练只覆盖单一工况（例如只 U=0.9、DDTH=1.5），评估到别的格就是**外推**，
    # 这正是上一轮定位到的"水平缺口"：我们 U 维敏感度 22.2pp vs 论文 9.0pp，
    # 且方向反转（U=0.9 吃亏 / U=0.95 占优，论文恰好相反）—— 基线对工况的响应
    # 是两个数据集共有的，所以这部分只能来自策略侧。
    # 这里按"每个 epoch 轮转一个网格点"的方式覆盖全部 12 格，使训练分布 == 评估分布。
    if STRATIFY_GRID:
        jnew_g, ddth_g, u_g = STRATIFY_GRID[ep % len(STRATIFY_GRID)]
        config.apply_disturbance(jnew=jnew_g, ddth=ddth_g, utilization=u_g,
                                  breakdown=False, rework=False, transport=False)
    ttc, nd, tb, mb, ab, info = tm.collect_episode(
        agents['task'], agents['machine'], agents['agv'], seed=ep, training=True)
    if not info['done']:
        raise RuntimeError(f'Incomplete training episode {ep}: {info["completed_jobs"]}/{info["n_jobs"]}')
    buffers['task'].extend(tb)
    buffers['machine'].extend(mb)
    buffers['agv'].extend(ab)
    if len(buffers['task']) >= MEMORY_SIZE:
        for k, ag in agents.items():
            last_stats[k] = ag.update(buffers[k])
            buffers[k].clear()
        updates += 1
    hist.append(ttc)
    if args.snapshot_every and (ep + 1) % args.snapshot_every == 0:
        _dump(f'ep{ep + 1}')
        print(f'  [快照] ep{ep + 1} 权重 -> '
              f'{os.path.join(os.path.relpath(config.MODEL_DIR), f"ep{ep + 1}")}')
    # 周期留出评估：论文是"从收敛阶段挑最优 DNN"，所以必须留下历史最优，而不是只看最后一个
    if args.eval_every and (ep + 1) % args.eval_every == 0:
        set_norm_training(False)
        # 固定 12 格 Table IV 网格评估（与最终 _eval_table_iv.py 同协议），
        # 避免继承"最后一次训练 episode 的轮转工况"造成曲线锯齿。
        m, per_cell = tm.evaluate_policy_grid(
            agents['task'], agents['machine'], agents['agv'],
            tm.TABLE_IV_GRID, BEST_SEEDS[:2])
        flag = ''
        if m < best_eval:
            best_eval, best_ep = m, ep + 1
            _dump('best')
            if not args.no_save:
                flag = ('  <- 新最优，已存 '
                        f'{os.path.join(os.path.relpath(config.MODEL_DIR), "best")}')
        print(f'  [选点评估] ep{ep + 1:4d}: 12格网格均值={m:9.0f}  '
              f'{[int(v) for v in per_cell]}'
              f'   历史最优={best_eval:9.0f}(ep{best_ep}){flag}')
    if (ep + 1) % 10 == 0:
        seg = np.array(hist[-10:])
        ents = '/'.join(f'{last_stats.get(k, {}).get("entropy", float("nan")):.2f}'
                        for k in ('task', 'machine', 'agv'))
        print(f'  ep {ep + 1:4d}/{args.episodes}  TTC近10平均={seg.mean():9.0f}  '
              f'最佳={min(hist):9.0f}  决策={nd}  更新={updates}  '
              f'策略熵(task/machine/agv)={ents}')

set_norm_training(False)
ev = tm.evaluate_policy(agents['task'], agents['machine'], agents['agv'],
                        EVAL_SEEDS[:args.eval_seeds])
print(f'\n留出评估(前{args.eval_seeds}个实例, 确定性): 平均={np.mean(ev):9.0f}  '
      f'{[int(x) for x in ev]}')
if best_ep is not None:
    print(f'  周期评估的历史最优: {best_eval:.0f} (ep{best_ep}) —— '
          f'报数/出图优先用 models_<tag>/best/，最后这个 episode 的权重不保证最优')
    print(f'  （上述选择是在 {BEST_SEEDS} 上做的，'
          + ('与报表实例独立，SP 无选点高估。）' if not _overlap else
             '与报表 EVAL_SEEDS 重叠 → SP 被选点高估，建议用 --best-seed-base 重跑。）'))

# ---- 权重报告：看 w_TS / w_MS / w_AS 是否还活着（旧口径下它们会被训成 0）----
print('\n=== 学到的权重（论文 Fig.9 口径，sigmoid 后；task_only 下机器/AGV 为原值）===')
w = tm.policy_weight_report(agents, EVAL_SEEDS[:args.eval_seeds])
for role, names in [('task', ['BEWT', 'LWKR', 'CR', 'EDD', 'S/RT', 'w_TS', 'w_READY']),
                    ('machine', ['SURM', 'SDPT', 'SCTM', 'w_MS']),
                    ('agv', ['SPUT', 'SCTA', 'SCPT', 'w_AS'])]:
    if role in w:
        print(f'  {role:8s} ' + '  '.join(f'{n}={v:.2f}' for n, v in w[role].items()))

# ---- Table III 消融自检（同一份权重跑 X 与四个消融，SP 逐实例算）----
import agent.state_action as sa    # noqa: E402

CONDS = [('X', ()), ('Sigmoid', ('sigmoid',)), ('TS', ('ts',)),
         ('MS', ('ms',)), ('AS', ('as',))]
res = {}
for name, flags in CONDS:
    sa.set_ablations(flags)
    res[name] = np.asarray(tm.evaluate_policy(
        agents['task'], agents['machine'], agents['agv'], EVAL_SEEDS[:args.eval_seeds]),
        dtype=float)
sa.set_ablations(())
x = res['X']
print(f'\n=== Table III 自检（SCORE_AGG={config.SCORE_AGG}, '
      f'SIGMOID_SCOPE={config.SIGMOID_SCOPE}）: SP^X_Y (%) mean/std ===')
print(f'  X TTC = {x.mean():.0f}')
for name, _ in CONDS[1:]:
    ok = x > 0
    sp = (res[name][ok] - x[ok]) / x[ok] * 100.0
    print(f'  {name:8s} TTC={res[name].mean():9.0f}   SP={sp.mean():+9.2f}% / {sp.std():7.2f}')
print('  [判读] TS/MS/AS 三列若都显著为正，说明 SEAT/SCTM/SCTA 真的在起作用；'
      '若仍≈0，说明该策略在训练里被自我关闭（需查口径或奖励）')

if not args.no_save:
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)
    for name, ag in agents.items():
        torch.save(ag.actor.state_dict(), os.path.join(config.MODEL_DIR, f'{name}_actor.pth'))
        torch.save(ag.critic.state_dict(), os.path.join(config.MODEL_DIR, f'{name}_critic.pth'))
    torch.save({'dims': dims, 'norm': state_norm_state_dict(),
                'caliber': dict(CAL_REC), 'soft_norm_tau': float(config.SOFT_NORM_TAU),
                'disruption': DIS, 'tag': TAG},
               os.path.join(config.MODEL_DIR, 'state_norm.pth'))
    # 口径同时落一份 json：评估/消融/Fig.7 用它自动恢复同一套口径
    dis_rec = None
    if DIS is not None:
        dis_rec = dict(DIS)
        dis_rec['Jnew_range'] = [int(config.DYNAMIC_JOBS_MIN), int(config.DYNAMIC_JOBS_MAX)]
    config.save_caliber(config.MODEL_DIR, CAL_REC, soft_norm_tau=config.SOFT_NORM_TAU,
                        disruption=dis_rec, tag=TAG)
    with open(os.path.join(config.LOG_DIR, 'caliber_train.csv'), 'w', encoding='utf-8') as f:
        f.write('episode,ttc\n')
        for i, t in enumerate(hist):
            f.write(f'{i + 1},{t}\n')
    print(f'\n已保存权重 -> {config.MODEL_DIR}')
    print(f'后续可用: python _ablate_decode.py --agg {config.SCORE_AGG} '
          f'--no-verify {os.path.basename(config.MODEL_DIR)}')
