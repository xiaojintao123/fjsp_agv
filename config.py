# -*- coding: utf-8 -*-
"""全局参数配置

本轮 (step 1~3) 的改动：
  1) 环境负荷重设 —— 之前的配置里 AGV 利用率 98%（唯一瓶颈、结构性过载），
     导致任何调度算法能撬动的空间只有 ~1.5%。现改为机器侧为主导、两个资源都留有余量。
  2) 奖励函数按论文 Algorithm 2 重写（见 train_mappo.compute_reward）。
  3) MUC 累积更新（见 MEMORY_SIZE）。

可用的环境变量覆盖（做 A/B 实验时不必改代码）：
  MAPPO_ALPHA_IDLE  奖励里的机器空闲项系数（STRICT=1 时默认 10.0，即论文
                    补充材料 D(8) 的 α=10；非 strict 时默认 2.0）
  MAPPO_ADV_MODE    优势估计方式：'gae'（默认）| 'episode'
  MAPPO_SCORE_AGG   候选分数聚合：'wavg'（默认，梯度不退化）| 'minmax'（旧行为）
  MAPPO_LOGIT_SCALE Categorical 逆温度（默认 6.0）
  MAPPO_SEED        训练随机种子（默认 0）
  MAPPO_RUN_TAG     运行标签：把权重/日志写到 models_<tag>/ 与 logs_<tag>/，
                    便于并行跑多组实验而不互相覆盖
"""
import os
os.environ.setdefault('MAPPO_STRICT', '1')
METHOD_VERSION = 6
MACHINE_QUEUE_MODE = 'assignment_fcfs'
DECODE_FILTER_ORDER = 'before_priority'
MACHINE_STATE_SF5_PAPER = False  # Legacy layout; v8 restores Table II CTM mean/std and DPT mean.

# ============ 车间配置（对齐论文第四章：8类机器共20台 + 10台AGV）============
NUM_MACHINE_TYPES = 8
MACHINES_PER_TYPE = [2, 3, 2, 3, 2, 3, 3, 2]   # 共20台
NUM_AGVS = 10

# ============ 工件配置 ============
# 论文 Section V-A：
#   3) Number of initial jobs: 20
#   4) Number of operations for a job: randi[4, 10]
#   5) Processing time of each operation: randi[10, 30] (min)
INITIAL_JOBS = 20              # 初始工件数
MIN_OPERATIONS = 4             # 论文: randi[4,10]
MAX_OPERATIONS = 10             # 论文: randi[4,10]
MIN_PROCESS_TIME = 10          # 最短加工时间(min)
MAX_PROCESS_TIME = 30          # 最长加工时间(min)

# ============ 动态到达配置 ============
ENABLE_DYNAMIC_ARRIVAL = True
# 论文 Section V-A：2) Number of new job arrivals Jnew: randi[100, 200]
# 每个实例在 reset() 里采样一次
DYNAMIC_JOBS_MIN = 100
DYNAMIC_JOBS_MAX = 200
DYNAMIC_JOBS_TOTAL = DYNAMIC_JOBS_MAX   # 兼容旧引用（env 用每次采样的 n_dynamic_jobs）

# 论文式(2)：MTBA = N_ope·TPT/(U·ΣNx) + (N_ope+1)·TLT/(U·l)
#   1) Utilization rate of workshop: U ∈ {0.9, 0.95}
# N_ope / TPT 取各自的均值；(2) 的 TLT 是"每个物流任务"的运输时间。
WORKSHOP_UTILIZATION = 0.9

# ============ 运输配置（论文 t(L1,L2) 运输时间矩阵）============
# 论文 Section V-A：6) The range of transportation time for each delivery task is
#   in [17, 204] (second)
# 且 t(L1,L2) 由 Tecnomatix Plant Simulation 的位置矩阵给出（原文 Fig.4）。
# 本实现用等价替代：给车间各位置定坐标（见 env/shop_env.LAYOUT），
# 由曼哈顿距离线性映射到 [17,204] 秒。物流任务含 pickup + delivery 两段
# （论文 line 249-250），故：
#   pickup 段  = t(AGV当前位置, 取料位置)      -> 与"选哪辆 AGV"有关
#   delivery段 = t(取料位置, 目的机器/成品区)  -> 与"选哪个任务/哪台机器"有关
TRANSPORT_TIME_MIN_SEC = 17
TRANSPORT_TIME_MAX_SEC = 204
TLT_SEC_ONE_LEG = (TRANSPORT_TIME_MIN_SEC + TRANSPORT_TIME_MAX_SEC) / 2.0    # 单段均值 110.5 s
TLT_SEC = TLT_SEC_ONE_LEG  # 配送段均值的范围中点估计，非作者公开给出的精确均值。

# 论文式(2)的 MTBA（min）
_N_OPE = (MIN_OPERATIONS + MAX_OPERATIONS) / 2.0
_TPT = (MIN_PROCESS_TIME + MAX_PROCESS_TIME) / 2.0
ARRIVAL_INTERVAL_MEAN = (_N_OPE * _TPT / (WORKSHOP_UTILIZATION * sum(MACHINES_PER_TYPE))
                         + (_N_OPE + 1) * (TLT_SEC / 60.0)
                         / (WORKSHOP_UTILIZATION * NUM_AGVS))

# 兼容旧引用（旧的"每次运输 randint(MIN,MAX) 分钟"模型已弃用）
MIN_TRANSPORT_TIME = TRANSPORT_TIME_MIN_SEC
MAX_TRANSPORT_TIME = TRANSPORT_TIME_MAX_SEC

# ============ 交货期配置 ============
# 论文式(3)：Di = Ai + DDTi·Σ_j mean_k(TPT_ijxk) + DDTi·(Ni+1)·TLT
# 论文 Section V-A：8) Due date tightness DDTi: randf[1, DDTH], DDTH ∈ {1.5, 2}
DDT_MIN = 1.0                  # randf[1, DDTH] 的下界
DDT_MAX = 1.5                  # DDTH = 1.5（另一档 DDTH=2）

# ============ 工件权重 ============
WEIGHTS = [1, 2, 4]
WEIGHT_PROBS = [0.2, 0.6, 0.2]

# ============ 奖励函数（论文 Algorithm 2）============
# r_t = [EWT(t) - EWT(t+1)] - ALPHA_IDLE * (机器总空闲时长 / 机器数)
#
# 实测（8留出实例，统一动作空间）：
#   ΣΔEWT ≡ -TTC（精确telescoping），量级 5126~15542
#   α·Σidle 在 α=20 时为 4282~5735，即奖励里约 44% 的量级、约 14% 的"跨策略差异"来自
#   机器空闲项。且它方向是反的：最好的规则(R9, TTC=5126)空闲罚最大(5129)，
#   而很差的规则(EDD+SCTM, TTC=14711)空闲罚最小(4282)。
#   所以 α=20 会让策略同时优化一个与目标相反的正则项，降到 2 只占 ~1.4%。
# 可用环境变量 MAPPO_ALPHA_IDLE 覆盖（做 A/B 不必改代码）：
#   0 -> 奖励严格等于 "−TTC 的增量"（ΣΔEWT ≡ −TTC，精确 telescoping），
#        与评价指标 min TTC 完全同向；
#   2 -> 论文口径（含机器空闲项）。但本环境实测该项与目标**反相关**：
#        最好的规则(R9, TTC=5126)空闲罚最大、很差规则(EDD+SCTM)空闲罚最小。
ALPHA_IDLE = float(os.environ.get(
    'MAPPO_ALPHA_IDLE',
    '10.0' if os.environ.get('MAPPO_STRICT', '0') == '1' else '2.0'))

# ============ 训练配置 ============
MAX_EPISODES = 2000  # Fig.5 displays 2000 episodes; explicit v5 experiment budget.
GAMMA = 0.99
GAE_LAMBDA = 0.95
# 学习率。论文补充材料 Section D 的随机搜索结果：
#   "Learning rate (linear decrease): 5e-5-2.5e-5-1e-5"
# 即训练全程线性递减 5e-5 -> 2.5e-5 -> 1e-5。用 MAPPO_STRICT=1 时启用递减；
# 不启用时保持恒定值（项目历史值 3e-4 / 1e-3）。
LR_ACTOR = float(os.environ.get('MAPPO_LR_ACTOR', '5e-5'))
LR_CRITIC = float(os.environ.get('MAPPO_LR_CRITIC', '5e-5'))
# 论文学习率三点（起/中/末），按 episode 进度线性插值
LR_SCHEDULE = (5e-5, 2.5e-5, 1e-5)
CLIP_EPS = 0.2

# ---- 论文补充材料 Section D 的其余超参（MAPPO_STRICT=1 时启用）----
# (1) 网络结构 Input-128-64-64-Output  (4) 熵系数 σ=0.01
# (3) MUC- minibatch - 复用次数: 6400-512-8   (5) 噪声向量长度 10
# (7) wTS/wMS/wAS = 5/1/5（固定超参）        (8) α = 10
STRICT = os.environ.get('MAPPO_STRICT', '0') == '1'
NET_HIDDEN = [128, 64, 64] if STRICT else [128, 128]

# 运输时间矩阵（论文补充材料 Section I / Table S-Ⅷ，23x23，单位秒）。
# 位置语义：1~20 机器、21 原材料区、22 成品区、23 AGV 区。
# 论文的矩阵实测自 Tecnomatix Plant Simulation，且因"车间外围是顺时针单向通道"
# 而**不对称**（解析后非对角最小 17、最大 204，与正文完全一致）。
# 关闭时退回历史的"曼哈顿距离线性映射"近似（旧产物用这条路径，保持不变）。
USE_TRANSPORT_MATRIX = os.environ.get(
    'MAPPO_USE_TMATRIX', '1' if STRICT else '0') == '1'
TRANSPORT_MATRIX_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'data', 'transport_matrix_23.npy')

# ============ AGV 模糊运输时间（论文方法，忠实复现拥塞效应）============
# 论文 Section III.4「Fuzzy Transportation Time」+ Section V-A 实测：当 AGV 执行运输任务时，
# 运输时间以约 10% 概率发生波动，幅度 [0, 10%]（来源：路径拥塞、AGV 加减速）。
# 即 实际 = 预定(矩阵) × (1+δ)，δ~U(0,0.10)，以 prob=0.10 触发；amp=0 严格退化为原环境（bit-exact）。
# 关键分离：调度侧（SCTA/SCPT/MAPPO 状态）用【预定时间】决策，实际执行才叠加 δ →
# 预定 CTA 与实际 CTA 偏差，正是论文里拥塞使基线/SCPT 退化、MAPPO 因在拥塞环境训练而鲁棒的机制。
# 论文默认参数：prob=0.10, amp=0.10。环境变量 MAPPO_FUZZY_AMP / MAPPO_FUZZY_PROB 覆盖。
MAPPO_FUZZY_AMP = float(os.environ.get('MAPPO_FUZZY_AMP', '0.0'))
MAPPO_FUZZY_PROB = float(os.environ.get('MAPPO_FUZZY_PROB', '0.10'))
# v5: explicit equation/reference interpretations; saved with every new model.
FUZZY_SCOPE = 'task'
EVALUATION_FUZZY_SEED = None
CR_REMAINING_MODE = 'processing_reference6'
EATP_INDEX_MODE = 'literal_eq6'
TRANSPORT_FORECAST_MODE = 'nominal'

# 任务释放规则（论文补充材料 B 节原文）：
#   "when the job only has one task that has been assigned an AGV but is not
#    finished, it releases its next task"
# 即：当该工件存在**1 个**已指派未完成的运输任务时，就释放下一段运输任务。
# 历史实现是"0 个在途才释放"，比论文晚一个任务，池中几乎没有"未就绪任务"，
# SEAT 因而退化。strict 下取 1（论文口径），否则保持 0。
TASK_RELEASE_MAX_INFLIGHT = int(os.environ.get(
    'MAPPO_RELEASE_INFLIGHT', '1' if STRICT else '0'))
ENTROPY_COEF = float(os.environ.get('MAPPO_ENTROPY_COEF',
                                    '0.01' if STRICT else '0.0'))
MEMORY_SIZE = int(os.environ.get('MAPPO_MUC', '6400' if STRICT else '4096'))
BATCH_SIZE = int(os.environ.get('MAPPO_BATCH', '512' if STRICT else '256'))
UPDATE_EPOCHS = int(os.environ.get('MAPPO_REUSE', '8' if STRICT else '10'))
# 式(24)：critic 输入末尾拼接长度 NOISE_LEN 的 N(0,ε²) 噪声向量，每
# NOISE_EVERY 个 episode 重抽一次（论文：随机生成一次并保持 100 集不变）。
NOISE_LEN = int(os.environ.get('MAPPO_NOISE_LEN', '10' if STRICT else '0'))
NOISE_EPS = float(os.environ.get('MAPPO_NOISE_EPS', '0.2'))  # Eq.(24), epsilon interpretation recorded in v5 audit.
NOISE_EVERY = int(os.environ.get('MAPPO_NOISE_EVERY', '100'))
# ============ 调整权重 w_TS / w_MS / w_AS（论文固定超参）============
# 论文补充材料 Section D 第 (7) 条："wTS: 5, wMS: 1, wAS: 5" —— 是随机搜索
# 调出来的**固定超参**，不是 actor 输出的一维。论文式(13)(14)(16) 的动作空间
# 只有 PDR 权重（5/3/3 维），调整权重在 Alg.1 line 3/9/16 的解码式里作为
# 标量系数出现：PVTS = Norm(Sigmoid(aTS)·PDRTS) + wTS·PVSEAT 等。
# 因此这里只保留固定值；MAPPO_W_ADJ_TASK/MACHINE/AGV 可覆盖做消融对照。
W_ADJ_VALUES = {'task': float(os.environ.get('MAPPO_W_ADJ_TASK', '5.0')),
                'machine': float(os.environ.get('MAPPO_W_ADJ_MACHINE', '1.0')),
                'agv': float(os.environ.get('MAPPO_W_ADJ_AGV', '5.0'))}
# 保留这两个开关仅为**读取旧 caliber.json** 的向后兼容（它们的语义已并入
# W_ADJ_VALUES）：旧模型是用 6/4/4 维动作训的，本仓库不再复现那条路径。
W_ADJ_FIXED = True
ADJ_SOFTPLUS = False
# 策略熵系数 σ。**论文式(21) 的目标函数里本来就有 σ·S[π(o;θ)] 这一项**，σ 由
# 随机搜索调参（其取值在补充材料的超参表里，正文未给），所以 σ>0 是论文口径、
# σ=0 反而是本仓库的历史设定的偏离。
# 换成 ACTION_DIST='categorical' 之后熵是**可优化的**（不像高斯那样是常数），
# 于是 σ 直接决定"策略能塌到什么程度"：
#   σ=0（历史默认）：实测 650 episode 后三个头的 raw 被推到 −7~−37，除主项外
#     sigmoid≈0 ⇒ 策略塌缩成一条固定规则（≈CR+SDPT+SPUT），"PDR 权重随状态动态
#     调整"的能力在数值上消失，Table III 的 Sigmoid 列也因此变成非物理数字。
#   σ=0.01：常见取值，用于抑制这种塌缩；同时会与 ACTION_LOGIT_SCALE 争夺探索强度。
# 训练脚本可用 --entropy-coef 覆盖。
# 取值见上方 STRICT 块：strict 时 σ=0.01 / MUC=6400 / bs=512 / 复用 8（论文补充材料
# Section D 第 (3)(4) 条），否则保持历史值 0.0 / 4096 / 256 / 10。
# （此处不再重复赋值，避免覆盖上面的 STRICT 计算。）

# 优势估计方式：'gae' = 论文的 per-decision GAE；'episode' = 每集一条 MC 优势。
# 实测 'gae' 下策略梯度在独立两半 batch 上 cos ≈ 0（即方向基本随机，训练不动），
# 'episode' 是为了验证"单步信用分配拿不到信号"这个判断而加的开关。
# 可用环境变量 MAPPO_ADV_MODE 覆盖：'gae' | 'episode'
ADV_MODE = os.environ.get('MAPPO_ADV_MODE', 'gae')

# ============ PopArt（论文 Algorithm 3 line 23-24）============
# 论文原文：
#   line 23: "Compute advantage estimate A via GAE using PopArt"
#   line 24: "Compute reward-to-go R on τ and normalize with PopArt"
# PopArt = 自适应输出层归一化：critic 在归一化尺度下预测，统计量更新后
# 把输出层权重/偏置重新缩放，使归一化尺度变化不会破坏已有函数逼近。
# 我们的 reward 量级随实例规模（Jnew 100→200）漂移近一倍，这一步是必需的。
POPART_ENABLED = os.environ.get('MAPPO_POPART', '1' if STRICT else '0') == '1'

# ============ 任务释放时刻（论文 IV-D 2a "improved task release moment"）============
# 'process_finish'：上一道工序**加工完成**时释放下一段运输任务（旧实现）。任务池里
#     的任务都是"工件已加工完、正等车"，于是任务选择几乎没有余地：实测 98.5% 的
#     决策点池里只有 1 个候选（均值 1.15），任务智能体不可学。
# 'transport_done'：上一段运输**送达**时就释放下一段运输任务（更早）。池子里会长期
#     存在"工件还在机器前排队/正在加工"的任务 —— 这正是论文里 SEAT/EATP 要处理的
#     "AGV 长时间等待"场景，也是任务智能体唯一有决策余地的情形。
# ⚠️ 但 'transport_done' **单独**打开会崩：池里大量任务尚未就绪，规则照选不误，
#     AGV 被占住干等，形成"AGV 等待↑ -> 运输↓ -> 机器队列↑ -> AGV 等待↑"的正反馈
#     （实测 R8 TTC 15,018 -> 322,008，horizon 1,840 -> 4,274 min）。崩溃的必要
#     条件有两个，缺一不可：
#       1) 决策点允许"没有就绪任务"时也派车（见 REQUIRE_READY_TASK）；
#       2) 任务动作空间里没有"取料就绪"这一列，表达不出"优先取就绪任务"
#          （见 agent/state_action.py 的 CAND_FEAT_DIM 说明）。
#     两者补齐后，4 seeds 实测：池候选 1.15 -> 17.1，而最优基线 TTC 16.7k /
#     horizon 1,821 ≈ 旧协议（14.7k / 1,827），环境不劣化、任务智能体有真实决策空间。
TASK_RELEASE_MOMENT = 'assign'      # 论文 B 节：任务一被指派就释放该工件的下一段

# 以下三个都是本仓库自创的"救环境"机制，论文里没有；按论文口径全部关闭。
# 关闭后 'assign' 释放会死锁（AGV 都去等未来任务），所以必须同时把候选集限制为
# "可立即取料"的任务（TASK_CANDIDATES_READY_ONLY=True）——这也是论文里 AGV
# "FCFS 取任务"隐含的前提。
AGV_DROP_UNREADY = False

# 同一工件同时只允许一个"在途运输"被指派（任务仍可提前进池，供 SEAT 观察）。
# 不加这条时，'assign' 释放下规则会把下一段也派出去，AGV 到位后干等到前道工序
# 结束，实测 120 件 0 完工。
TASK_ASSIGN_ONE_INFLIGHT = False

# AGV 预约制（本仓库自创，论文没有）：置 0 关闭，回到"指派即占用、到点出发"。
AGV_RESERVE_WITHOUT_WAIT = False
AGV_RESERVE_CAP = 0

# 决策点是否要求"池里至少有一个**可立即取料**的任务"。
#   False（旧行为）：只要"任务池非空 + 有 AGV 空闲"就构成决策点，于是池里全是
#       "工件还在加工"的任务时，也必须强行派一辆车去等 —— 这会把"空闲 AGV"变成
#       "占着等待的 AGV"（AGV.is_idle 只看 current_task），把救援能力抽干。
#       实测 'transport_done' 下 83.8% 的决策点没有任何就绪任务。
#   True：没有就绪任务时不算决策点，时间继续推进、AGV 保持空闲，直到有任务可
#       真正取料。'process_finish' 下池中任务始终就绪，此开关对它是 no-op。
REQUIRE_READY_TASK = False

# 任务智能体的**候选集**是否限制为"可立即取料"的任务（= env._task_ready）。
#
#   False（**论文口径**，当前默认）：候选集 = 任务池全量（含提前释放但尚未就绪的
#       任务）。论文 Table III 对 SEAT 的解释原文：
#         "some tasks in the task pool are put in advance, and their jobs may be
#          being processed on the machine. If these tasks are selected, a
#          long-time wait of AGV will occur. Rule SEAT can avoid this situation."
#       —— 论文的任务池**确实包含未就绪任务**，SEAT(EATP) 的作用就是让智能体
#       避开它们。若用硬掩码把候选限制成就绪集，则 EATP 在所有候选上恒等
#       （实测跨度恒为 0.000），SEAT 列退化成常数、w_TS=5 完全失效 ——
#       论文给 SEAT 的全部意义都会消失。
#       实测（论文口径，2 个实例）：池均值 33~41 个任务，其中**可立即取料
#       只有 1.2 个**，即 95% 以上的候选是"工件还在机器上加工"的任务 ——
#       这就是 SEAT 要解决的具体问题。
#       配套地 env 侧保留 REQUIRE_READY_TASK=True（决策点仍要求池里有可取料的
#       任务，AGV 不无谓干等），并让 AGV 到点等待工件就绪（AGV_DROP_UNREADY=0）。
#
#   True（旧口径）：候选集 = 可执行任务集。SEAT 无区分度，仅用于消融对照。
TASK_CANDIDATES_READY_ONLY = False

# ============ 是否在**全局状态 SF2** 里补"机器故障 / 剩余维修时间"两维 ============
#
# 为什么需要：env.candidate_machines() 会把故障机从**机器智能体的候选集**里剔除，
# 所以故障机在候选特征里根本不存在（往 get_machine_state 加 is_broken 会恒为 0、
# 是无效改动）。但故障机在 get_global_state 的 SF2 里表现为"空闲 + busy_until
# 已过期"，与被修复后的真空闲机**完全不可区分** —— 于是三个智能体都不知道
# "哪台机器正在停机、还要修多久"。开启本开关即在 SF2 每台机器后补两维：
#   is_broken(current_time) 、 max(0, broken_until - current_time)/100
#
# 实测动机（本仓库）：Fig.7(a) 下 vs R8 的表现随故障率强烈恶化 ——
#   Ag=0.025 训练 1500 ep -> vs R8 −3.42%；Ag=0.05 三种组合 -> −13.1%~−20.0%。
# 但注意：这条证据只是**相关**，也可能是"高故障率下训练本身更难"（实测 Ag=0.05
# 的策略 SDPT 主导率只有 55.2%，而无故障权重是 73.3%），所以本开关默认关闭、
# 作为对照实验使用，不要默认打开。
#
# 代价：状态维度变化（每台机器 +2，20 台机器即 +40 维），必须从零重训；且属于
# **偏离论文状态空间**的改动。因此该值会写进 caliber.json 并由评估脚本自动恢复，
# 避免"训练开、评估关"导致维度断言失败。
# 环境变量 MAPPO_BREAKDOWN_STATE=1 可覆盖。
BREAKDOWN_STATE = os.environ.get('MAPPO_BREAKDOWN_STATE', '0').strip() not in (
    '', '0', 'false', 'False', 'no')

# ============ 探索分布 ============
# 论文 Section IV-F 原文（paper_text.txt 第 477-482 行）：
#   "During the training process, each weight provided by each actor network is
#    sampled from a Gaussian distribution where the mean is the output value and
#    the standard deviation is 1. In this way, the agents can obtain different
#    trajectories and learn from them. In the application process, each output
#    value of each actor network is directly used as a PDR weight."
#
#   => 动作空间 = **连续的 PDR 权重向量**（不是离散候选）；
#      训练时对权重做 Normal(μ, σ=1) 采样，评估时直接用 μ（"each output value
#      ... is directly used as a PDR weight"）。
#   => 因此 σ≡1 固定、熵为常数（6/4 维高斯解析熵），是**论文原式**而非缺陷。
#
# 'gaussian'（**论文原式，当前默认**）：对权重向量做 Normal(μ, ACTOR_STD=1) 采样，
#     再按论文式(16)(17)(18)(20) 解码并 argmax。评估用 μ（确定性）。
# 'categorical'：在离散候选上定义 Categorical(logits)。**这是本仓库自创的偏离**，
#     论文没有这个动作空间。保留仅为消融对照。
#
# 重要澄清（修正早前判断）：'gaussian' 下"采样后 argmax 翻转率低"（task 0.3~0.6%）
#     并不等于梯度为零。PPO 的策略梯度是 ∇log π(a|s)·A，对高斯而言
#     ∇_μ log N(a;μ,σ²) = (a-μ)/σ²，与 argmax 是否翻转无关 —— 翻转率低只说明
#     "同一个决策点下换不换候选"这件事变化少，不影响权重向量本身的梯度方向。
#     论文正是靠这个连续权重梯度来学 PDR 权重随状态的变化（Fig.9）。
ACTION_DIST = os.environ.get('MAPPO_ACTION_DIST', 'gaussian')

# 候选最终分数的聚合方式（env 覆盖：MAPPO_SCORE_AGG）
#   'minmax'（旧行为）：final = minmax_c(Σ_k w_k·S_k) + Σ_j w_j·adj_j
#   'wavg'  （修复后，当前默认）：final = Σ_k w_k·S_k / Σ_k w_k + Σ_j w_j·adj_j
#
# 为什么必须换掉 minmax：minmax 是**逐候选**做的极差归一化，它把"最好候选→1、
# 最差候选→0"这件事**无条件**完成，于是
#     logits = scale · (minmax + adj)
# 在 adj 关闭时恒等于 scale·{0,1,2,...}，**与 PDR 权重 w_k 完全无关**。
# 实测（machine 智能体，2 个候选，adj 关闭、scale=6）：
#     raw_sdpt +0.0 / +1.0 / +5.0  ->  logits 恒为 [0.0, 6.0]
#     ∂logits/∂raw 的最大绝对值 = 3.3e-05（≈0，只来自边界翻转）
# 后果：机器选择是性能主杠杆（SDPT 18.5k vs SCTM 28.4k），但机器策略头**梯度是
# 死的**，只能靠随机边界翻转摸奖 —— 这就是"_verify_cat 里 machine/agv 的
# cos(两半梯度) ≈ −0.13/−0.08（方向基本随机）"和"策略连最优固定规则(16.3k)都
# 追不上"的根因。
#
# 'wavg' 把加权和按 Σ_k w_k 归一化：值域同样是 [0,1]（保持 ACTION_LOGIT_SCALE
# 的语义、无需重调温度），但 ∂final_c/∂w_k ∝ (S_ck − final_c)/Σw 处处非零；且
# Σ_k w_k 对所有候选是同一个常数，所以 **argmax 与 minmax 完全一致** ——
# 论文口径的 R1~R10（adj 关闭）数值一字不变，只把策略头的梯度救回来。
#
# 'softminmax'（可微归一化，本轮新增）：论文式(18) 的 Min-Max 换成**可微的软
# Min-Max**，其余与 'minmax' 完全相同。硬 Min-Max 有两个几何上的死点：
#   1) 最优候选恒被映到 1、最差恒被映到 0，于是顶部的 ∂y/∂x 恒为 0（实测
#      ∂logits/∂raw 最大绝对值 3.3e-05）—— 加权和"好多少"完全不进梯度；
#   2) 归一化后候选间 logit 差恒等于 ACTION_LOGIT_SCALE，softmax 必然饱和。
# 软 Min-Max 用 log-sum-exp 代替 min/max：
#     smax_τ(x) = τ·log Σ_c exp(x_c/τ)      ≥ max_c x_c
#     smin_τ(x) = −τ·log Σ_c exp(−x_c/τ)    ≤ min_c x_c
#     y_c       = (x_c − smin_τ) / (smax_τ − smin_τ) ∈ [0, 1]
# 它是 x 的**严格单调**函数（⇒ argmax 与硬 Min-Max 逐候选完全一致，解码口径
# 一字不变），同时在每个候选上都给出非零梯度；τ→0⁺ 时逐点收敛回式(18)的硬
# Min-Max。也就是说：**训练用软 Min-Max（梯度活的），解码/报告仍可切回硬
# Min-Max（数值与论文式(18)一致）**。
#
# ⚠️ 必须作用在**尺度不变**的量上：硬 Min-Max 对 w 的任意正数倍缩放是恒等的，
# 软版本会丢掉这个不变性 —— w 整体缩小时 x→0、y→常数（均匀分布）且梯度趋于 0，
# 是个平坦陷阱方向。所以实现里先除以 Σ_k|w_k|（见 state_action.soft_minmax_input
# / train_mappo.candidate_logits）。实测教训：不除的话 650 episode 训练会死在
# 那里（三个头 raw 被推到 −11~−38、sigmoid 全 0），确定性留出评估 76.4 万
# （基线 1.5 万），而训练时的采样口径还显示"≈5 万"，很容易被误读成"还行"。
SCORE_AGG = os.environ.get('MAPPO_SCORE_AGG', 'minmax')

# 'softminmax' 的温度 τ（可用 MAPPO_SOFT_TAU 覆盖）。
# τ 同时控制"多接近论文式(18)"与"梯度多大"：τ→0⁺ 回到硬 Min-Max（梯度死），
# τ 越大越平滑。候选上 x 的极差典型量级是 0.3~1.0（各 PDR 列已归一化到 [0,1]，
# 加权和再除以 Σw），所以 τ 取同一量级最合适；实测见 _probe_softnorm.py。
SOFT_NORM_TAU = float(os.environ.get('MAPPO_SOFT_TAU', '1.0'))

# Categorical 的逆温度：logits = final * ACTION_LOGIT_SCALE。
# final ∈ [0, 1+w_adj] ⊂ [0,2]，即候选间的 logit 差 ≈ 2·SCALE。
# 它同时是"探索强度"旋钮：
#   过大（如 20）→ 策略等价于 argmax(final)，退回确定性规则、无探索；
#   过小（如 0.5）→ 20 个候选上接近均匀分布，等于随机调度。
# 6.0 让初始化时（w≈0.5）argmax 的命中率约 25%~40%，既有探索又不过噪。
# 可用环境变量 MAPPO_LOGIT_SCALE 覆盖，便于按论文的"随机搜索调参"做小范围搜索。
ACTION_LOGIT_SCALE = float(os.environ.get('MAPPO_LOGIT_SCALE', '6.0'))

# 训练随机种子（env 覆盖 MAPPO_SEED）。论文用随机搜索调参、再从收敛阶段挑最优
# DNN；这里用不同种子训多条独立轨迹再挑最优，属同一口径。env 实例种子是
# ShopEnv(seed=episode) 逐实例固定的，所以换种子只改策略初始化与动作采样。
TRAIN_SEED = int(os.environ.get('MAPPO_SEED', '0'))

# 仅 ACTION_DIST='gaussian' 时生效（论文 Section IV-F 取 1.0）。
# 实测问题：raw 权重空间里 σ=1 的采样噪声**远大于**有用信号 —— 在策略均值附近
# 只加 σ=0.1 的扰动，TTC 就已在 7512~12312 之间乱跳（std≈2159），而"均值 -> 最优
# 固定规则"这条路上的可用收益总共才 ~5600。
ACTOR_STD = 1.0

# 三个智能体都是小MLP，且每个决策点只前向 batch=1 的6个张量。用 GPU 时
# 每次都伴随 host<->device 拷贝和 .item()/.cpu() 同步，实测 13 s/episode；
# 同样的代码在 CPU 上只要约 1 s/episode（快12倍）。
FORCE_CPU = True

# ============ 评估 ============
EVAL_SEEDS = [10001, 10002, 10003, 10004, 10005, 10006, 10007, 10008]  # 与训练seed(0..MAX_EPISODES-1)不重叠
EVAL_INTERVAL = 150
LOG_INTERVAL = 25

# ============ 扰动事件配置（论文 Section V-A 2)、IV-B 2)~4)）============
# 四类扰动：新工件到达（ENABLE_DYNAMIC_ARRIVAL）+ 机器故障 + 工件返工 + 模糊运输时间
ENABLE_DISRUPTIONS = False             # 总开关（默认关，不影响既有训练口径）
DISRUPTION_MACHINE_BREAKDOWN = True    # 机器故障：Ag = MTTR/(MTBF+MTTR)
DISRUPTION_REWORK = True               # 工件返工：JRP
DISRUPTION_VARIABLE_TRANSPORT = True   # 模糊运输时间
BREAKDOWN_LEVEL = 0.05                 # 论文：Ag ∈ {0.025, 0.05}
BREAKDOWN_DURATION = 3.0 * (MIN_PROCESS_TIME + MAX_PROCESS_TIME) / 2.0   # MTTR = 3·TPT ≈ 60
REWORK_RATE = 0.03                     # 论文：JRP ∈ {0.03, 0.06}
TRANSPORT_VARIANCE_PROB = 0.1          # 论文：波动概率约 10%
TRANSPORT_VARIANCE = 0.1               # 论文：波动幅度 [0, 10%]
BREAKDOWN_RATE = BREAKDOWN_LEVEL       # 旧名，兼容引用


def _mtba(utilization=None):
    """论文式(2)：MTBA = N_ope·TPT/(U·ΣNx) + (N_ope+1)·TLT/(U·l)"""
    u = WORKSHOP_UTILIZATION if utilization is None else float(utilization)
    return (_N_OPE * _TPT / (u * sum(MACHINES_PER_TYPE))
            + (_N_OPE + 1) * (TLT_SEC / 60.0) / (u * NUM_AGVS))


def apply_disturbance(Ag=None, JRP=None, jnew=None, utilization=None,
                      breakdown=None, rework=None, transport=None, ddth=None):
    """按论文 Fig.7 的三组参数设置扰动（**必须在 ShopEnv 构造前调用**）

        Fig.7(a) 六组 (Ag, Jnew)   —— 新工件到达 + 机器故障
        Fig.7(b) 六组 (JRP, Jnew)  —— 新工件到达 + 工件返工
        Fig.7(c) 三组 (Jnew)       —— 新工件到达 + 模糊运输时间

    jnew 同时写入 DYNAMIC_JOBS_MIN/MAX（randint(min,max)，min==max 即固定值）。

    ddth = 论文 Section V-A 8) 的交货期松紧档 DDTH ∈ {1.5, 2}：每个工件的
    DDTi ~ randf[1, DDTH]，由 env/job.py 在**生成工件时**读 cfg.DDT_MAX。
    论文 Table IV 的 12 组实例是 (Jnew, DDTH, U) = {100,150,200}×{1.5,2}×{0.9,0.95}
    的笛卡尔积、每组 5 个实例；此前 DDT_MAX 只是写死的常量、没有任何入口能改，
    所以"Table IV"实际只覆盖了 DDTH=1.5 的一半网格 —— 补上这一档才可能对齐。
    """
    global ENABLE_DISRUPTIONS, BREAKDOWN_LEVEL, BREAKDOWN_RATE, REWORK_RATE
    global DYNAMIC_JOBS_MIN, DYNAMIC_JOBS_MAX, DYNAMIC_JOBS_TOTAL
    global WORKSHOP_UTILIZATION, ARRIVAL_INTERVAL_MEAN, DDT_MAX
    global DISRUPTION_MACHINE_BREAKDOWN, DISRUPTION_REWORK
    global DISRUPTION_VARIABLE_TRANSPORT

    ENABLE_DISRUPTIONS = True
    if breakdown is not None:
        DISRUPTION_MACHINE_BREAKDOWN = bool(breakdown)
    if rework is not None:
        DISRUPTION_REWORK = bool(rework)
    if transport is not None:
        DISRUPTION_VARIABLE_TRANSPORT = bool(transport)
    if Ag is not None:
        BREAKDOWN_LEVEL = float(Ag)
        BREAKDOWN_RATE = float(Ag)
    if JRP is not None:
        REWORK_RATE = float(JRP)
    if jnew is not None:
        DYNAMIC_JOBS_MIN = DYNAMIC_JOBS_MAX = DYNAMIC_JOBS_TOTAL = int(jnew)
    if utilization is not None:
        WORKSHOP_UTILIZATION = float(utilization)
        ARRIVAL_INTERVAL_MEAN = _mtba(utilization)
    if ddth is not None:
        DDT_MAX = float(ddth)
    return {'Ag': BREAKDOWN_LEVEL, 'JRP': REWORK_RATE,
            'Jnew': DYNAMIC_JOBS_MIN, 'U': WORKSHOP_UTILIZATION,
            'DDTH': DDT_MAX}


# ============ 论文动作解码口径（Table III / IV 复现用）============
# 'all'（旧行为）：三个智能体的全部权重都过 sigmoid
# 'task_only'（论文式(16)）：只有任务智能体的 5 个 PDR 权重过 sigmoid，
#     机器/AGV 的 PDR 权重与三家的调整权重 w_TS/w_MS/w_AS 都用 raw 输出
SIGMOID_SCOPE = os.environ.get('MAPPO_SIGMOID_SCOPE', 'task_only')

# SEAT 特征列（任务候选第 5 列，对应 w_TS）的取值口径（env 覆盖：MAPPO_SEAT_MODE）
#   'remaining'（默认，旧行为）：EATP = job.remaining_processing_time，即整件
#       剩余总工时。它**不是**"这个任务还要多久才能取料"，state_action.py 的实测
#       注释已写明它表达不出"避开未就绪任务"（因此 TS 消融常年为 0 或负）。
#   'wait'      : EATP = env._job_ready_time(job, task) - current_time，即真正
#       "还要等多久才能取料"，SEAT 才具备论文声称的能力。
# 默认保持 'remaining'：旧口径（ready_only=True）下该列仍在变化、可能影响既有
# 结论，所以新口径只在新实验里显式开启，已达标的产物不受影响。
SEAT_MODE = os.environ.get(
    'MAPPO_SEAT_MODE',
    'eatp' if os.environ.get('MAPPO_STRICT', '0') == '1' else 'remaining')


def apply_paper_caliber(score_agg='minmax', sigmoid_scope='task_only',
                        ready_only=False, require_ready=False,
                        release_moment='assign', breakdown_state=None,
                        seat_mode=None):
    """切到论文 Section IV-D 的动作解码口径（必须在启动训练/评估前调用）

    论文口径的五项（每项都有原文依据）：
      1) 聚合用候选上 Min-Max（论文式(18) 的 Norm），而不是本仓库为救梯度加的
         'wavg'。
      2) 只对任务智能体的 PDR 权重做 sigmoid（式(16)），机器/AGV 用 raw
         （Algorithm 1 line 9/16）。
      3) 任务池 = **全池**（含提前释放但未就绪的任务）：论文 Table III 说 SEAT
         的作用是让智能体避开"工件还在机器上加工"的任务，若用硬掩码把候选限制
         到就绪集，EATP 在所有候选上恒等（实测跨度 0.000），SEAT 退化成常数、
         w_TS=5 完全失效。
      4) 释放时刻 'assign'（补充材料 B 节：任务一被指派就释放该工件的下一段）。
      5) SEAT 用式(6) 的 EATP（'eatp'），即"到本任务取料为止"的剩余加工+运输。
    """
    global SCORE_AGG, SIGMOID_SCOPE, TASK_CANDIDATES_READY_ONLY
    global REQUIRE_READY_TASK, TASK_RELEASE_MOMENT, BREAKDOWN_STATE, SEAT_MODE
    SCORE_AGG = score_agg
    SIGMOID_SCOPE = sigmoid_scope
    TASK_CANDIDATES_READY_ONLY = ready_only
    REQUIRE_READY_TASK = require_ready
    TASK_RELEASE_MOMENT = release_moment
    if breakdown_state is not None:      # None = 保持现值（旧调用点不受影响）
        BREAKDOWN_STATE = bool(breakdown_state)
    if seat_mode is not None:            # None = 保持现值（旧调用点不受影响）
        SEAT_MODE = seat_mode
    return {'SCORE_AGG': SCORE_AGG, 'SIGMOID_SCOPE': SIGMOID_SCOPE,
            'TASK_CANDIDATES_READY_ONLY': TASK_CANDIDATES_READY_ONLY,
            'REQUIRE_READY_TASK': REQUIRE_READY_TASK,
            'TASK_RELEASE_MOMENT': TASK_RELEASE_MOMENT,
            'BREAKDOWN_STATE': BREAKDOWN_STATE,
            'SEAT_MODE': SEAT_MODE}


# 口径快照文件名：训练脚本把它写在 models_<tag>/ 下，评估/消融脚本自动恢复，
# 避免"训练用一套口径、评估用另一套"（确定性解码 argmax 的含义会变，数字不可比）。
CALIBER_FILE = 'caliber.json'


def save_caliber(model_dir, caliber, soft_norm_tau=None, disruption=None, tag=None):
    """把训练口径落盘（供评估/消融脚本自动恢复）"""
    import json
    os.makedirs(model_dir, exist_ok=True)
    d = dict(caliber)
    d['METHOD_VERSION'] = METHOD_VERSION
    d['DISTURBANCE_STRATEGY_VERSION'] = METHOD_VERSION
    for key in ('FUZZY_SCOPE','CR_REMAINING_MODE','EATP_INDEX_MODE','TRANSPORT_FORECAST_MODE',
                'MACHINE_QUEUE_MODE','DECODE_FILTER_ORDER','MACHINE_STATE_SF5_PAPER'):
        d[key] = globals()[key]
    for key in ('STRICT', 'NET_HIDDEN', 'USE_TRANSPORT_MATRIX', 'TASK_RELEASE_MAX_INFLIGHT',
                'TASK_ASSIGN_ONE_INFLIGHT', 'AGV_DROP_UNREADY', 'AGV_RESERVE_WITHOUT_WAIT',
                'AGV_RESERVE_CAP', 'MAPPO_FUZZY_AMP', 'MAPPO_FUZZY_PROB', 'TLT_SEC',
                'ALPHA_IDLE', 'GAMMA', 'GAE_LAMBDA', 'LR_SCHEDULE', 'NOISE_LEN',
                'NOISE_EPS', 'NOISE_EVERY', 'BATCH_SIZE', 'MEMORY_SIZE', 'UPDATE_EPOCHS'):
        d[key] = globals()[key]
    if soft_norm_tau is not None:
        d['SOFT_NORM_TAU'] = float(soft_norm_tau)
    if disruption is not None:
        d['disruption'] = disruption
    if tag is not None:
        d['tag'] = tag
    with open(os.path.join(model_dir, CALIBER_FILE), 'w', encoding='utf-8') as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
    return d


def apply_saved_caliber(model_dir, verbose=False):
    """从检查点恢复**训练时**的动作解码口径（models_<tag>/caliber.json）

    训练 / 评估 / 消融 / 图 7 必须用同一套口径，否则确定性动作（argmax）的含义
    就变了。文件不存在（旧检查点、train_mappo.py 直接训的）时返回 None 并保持
    当前 config 现值 —— 与旧行为完全一致。
    """
    import json
    p = os.path.join(model_dir, CALIBER_FILE)
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding='utf-8') as f:
            d = json.load(f)
    except Exception:
        return None
    if 'SOFT_NORM_TAU' in d:
        globals()['SOFT_NORM_TAU'] = float(d['SOFT_NORM_TAU'])
    # Do not silently reinterpret legacy checkpoints with v5 definitions.
    globals()['FUZZY_SCOPE'] = d.get('FUZZY_SCOPE','leg')
    globals()['CR_REMAINING_MODE'] = d.get('CR_REMAINING_MODE','total')
    globals()['EATP_INDEX_MODE'] = d.get('EATP_INDEX_MODE','pickup_prefix')
    globals()['TRANSPORT_FORECAST_MODE'] = d.get('TRANSPORT_FORECAST_MODE','actual_remaining')
    globals()['MACHINE_QUEUE_MODE'] = d.get('MACHINE_QUEUE_MODE', 'assignment_fcfs')
    globals()['DECODE_FILTER_ORDER'] = d.get('DECODE_FILTER_ORDER', 'before_priority')
    globals()['MACHINE_STATE_SF5_PAPER'] = bool(d.get('MACHINE_STATE_SF5_PAPER', False))
    if d.get('METHOD_VERSION', 1) >= 2:
        for key in ('USE_TRANSPORT_MATRIX', 'TASK_RELEASE_MAX_INFLIGHT',
                    'TASK_ASSIGN_ONE_INFLIGHT', 'AGV_DROP_UNREADY',
                    'AGV_RESERVE_WITHOUT_WAIT', 'AGV_RESERVE_CAP',
                    'MAPPO_FUZZY_AMP', 'MAPPO_FUZZY_PROB', 'TLT_SEC'):
            if key in d:
                globals()[key] = d[key]
    out = apply_paper_caliber(
        score_agg=d.get('SCORE_AGG', SCORE_AGG),
        sigmoid_scope=d.get('SIGMOID_SCOPE', SIGMOID_SCOPE),
        ready_only=d.get('TASK_CANDIDATES_READY_ONLY', TASK_CANDIDATES_READY_ONLY),
        require_ready=d.get('REQUIRE_READY_TASK', REQUIRE_READY_TASK),
        release_moment=d.get('TASK_RELEASE_MOMENT', TASK_RELEASE_MOMENT),
        breakdown_state=d.get('BREAKDOWN_STATE', BREAKDOWN_STATE),
        seat_mode=d.get('SEAT_MODE', None))   # 旧检查点没有这个键 -> None = 保持现值
    # wTS/wMS/wAS 是论文 D(7) 的固定超参 5/1/5，必须跟着口径一起恢复，
    # 否则同一份权重在不同环境下会解出不同的动作。
    if 'W_ADJ_VALUES' in d:
        globals()['W_ADJ_VALUES'] = {k: float(v) for k, v in d['W_ADJ_VALUES'].items()}
        out['W_ADJ_VALUES'] = globals()['W_ADJ_VALUES']
    if 'ACTION_DIST' in d:
        globals()['ACTION_DIST'] = str(d['ACTION_DIST'])
        out['ACTION_DIST'] = globals()['ACTION_DIST']
    if 'POPART_ENABLED' in d:
        globals()['POPART_ENABLED'] = bool(d['POPART_ENABLED'])
        out['POPART_ENABLED'] = globals()['POPART_ENABLED']
    # 旧检查点兼容：这两个键只在本仓库历史上出现过，保留读取以免报错。
    if 'W_ADJ_FIXED' in d:
        globals()['W_ADJ_FIXED'] = bool(d['W_ADJ_FIXED'])
    if 'ADJ_SOFTPLUS' in d:
        globals()['ADJ_SOFTPLUS'] = bool(d['ADJ_SOFTPLUS'])
    if verbose:
        print(f'  [caliber] 已按 {p} 恢复训练口径：'
              + '  '.join(f'{k}={v}' for k, v in out.items()))
        if 'SOFT_NORM_TAU' in d:
            print(f'  [caliber] SOFT_NORM_TAU={d["SOFT_NORM_TAU"]}'
                  + (f'   训练扰动={d.get("disruption")}' if d.get('disruption') else ''))
    return out

# ============ 路径 ============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 运行标签：并行跑多组实验时用 MAPPO_RUN_TAG 把权重与日志写到独立目录，
# 避免各组互相覆盖 models/ 与 logs/。默认空 = 原来的 models/ 与 logs/。
RUN_TAG = os.environ.get('MAPPO_RUN_TAG', '').strip()
_RUN_SUFFIX = f'_{RUN_TAG}' if RUN_TAG else ''
MODEL_DIR = os.path.join(BASE_DIR, "models" + _RUN_SUFFIX)
LOG_DIR = os.path.join(BASE_DIR, "logs" + _RUN_SUFFIX)
