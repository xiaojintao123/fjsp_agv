# FJSP-AGV：基于多智能体强化学习的柔性作业车间与 AGV 联合调度

本仓库是对下面这篇论文的**复现工作区**（环境、三智能体 MAPPO、10 条复合 PDR 基线与全部实验脚本）：

> Li et al., *Real-Time Scheduling for Flexible Job Shop With AGVs Using Multiagent Reinforcement Learning and Deep Reinforcement Learning*, **IEEE TSMC**, 2025.

实现按论文 Section IV 与补充材料逐条对齐：任务 / 机器 / AGV 三个智能体分别输出 PDR 权重与调整项，经论文式 (13)(14)(16)(18) 解码成调度动作；训练使用 MAPPO（GAE、PopArt、MUC 累积更新、学习率线性衰减、critic 噪声向量）。复现结论、方法对齐清单与残差归因见 **[REPORT.md](REPORT.md)**。

## 主要特性

- **车间**：8 类机器共 20 台 + 10 台 AGV；初始 20 件、动态到达 100–200 件；到达间隔按式 (2)、交货期按式 (3)。
- **动作空间**：连续 PDR 权重（任务 5 维 / 机器 3 维 / AGV 3 维）+ 调整权重 `w_TS/w_MS/w_AS = 5/1/5`，Min-Max 聚合后 argmax。
- **基线**：复合 PDR `R1`–`R10`（论文 Table III/IV 对比对象）、就绪感知补充基线 `R11`–`R13`，以及单规则基线。
- **扰动**：机器故障（`Ag`）、工件返工（`JRP`）、模糊运输时间（10% 概率、[0, 10%] 幅度）。
- **口径管理**：`config.apply_paper_caliber()` 统一切换解码口径；训练时把口径写入 `models_<tag>/caliber.json`，评估/消融脚本自动恢复，避免"训练一套、评估另一套"。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `config.py` | 全局参数与论文口径开关（车间规模、扰动、网络与训练超参） |
| `env/shop_env.py` | 车间仿真主循环（决策点、任务池、扰动、统计） |
| `env/job.py`, `env/machine.py`, `env/agv.py` | 工件、机器、AGV 实体与状态 |
| `env/rescheduling.py` | 故障 / 返工后的回池重排与在途保护 |
| `agent/state_action.py` | 状态与候选特征、动作解码、PDR 打分、SEAT/EATP 等机制 |
| `agent/pdr_baseline.py` | 单规则 / 传统 PDR 基线 |
| `composite_pdr.py` | 复合 PDR `R1`–`R13` 与纯规则解码口径 |
| `train_mappo.py` | 三智能体 MAPPO 训练主程序 |
| `_eval_saved.py` | 用已保存权重评估 MAPPO 与基线，计算论文式 (26) 的 SP 指标 |
| `data/transport_matrix_23.npy` | 23×23 运输时间矩阵（1–20 机器、21 原料区、22 成品区、23 AGV 区） |
| `tests/` | 环境、配置、解码口径的单元测试（unittest） |
| `factory_worker/` | 工厂排程场景的二阶段实验模块（独立包，自带测试） |
| `*_vNN.py` | 各轮实验脚本：训练 / 评估 / 消融 / 归因，版本号递增 |
| `logs/`, `logs_sweep/`, `logs_*/` | 小体量实验日志、SVG/PNG 图表样例 |
| `REPORT.md` | 复现报告（结论、逐条对齐、残差归因） |

## 环境依赖

- Python 3.12
- `torch >= 2.5`、`numpy >= 2.0`、`matplotlib >= 3.8`（见 [requirements.txt](requirements.txt)）
- 默认强制 CPU 训练（`config.FORCE_CPU = True`）：每个决策点只前向 batch=1，GPU 反而更慢。

```powershell
pip install -r requirements.txt
```

## 快速开始

```powershell
# 1) 开启论文严格口径（补充材料 Section D 的网络与训练超参、式 (6) 的 EATP 等）
$env:MAPPO_STRICT = "1"

# 2) 训练（参数为 episode 数；不传则用 config.MAX_EPISODES = 2000）
python train_mappo.py 600

# 3) 评估已保存权重：MAPPO + R1–R10
python _eval_saved.py fast

# 4) 全量基线（额外 5 条单规则）
python _eval_saved.py all

# 5) 单元测试
python -m unittest discover -s tests -v
```

训练产物默认写入 `models/` 与 `logs/`。并行跑多组实验时设置运行标签即可隔离目录：

```powershell
$env:MAPPO_RUN_TAG = "myrun"   # -> models_myrun/、logs_myrun/
```

常用环境变量：`MAPPO_SEED`（训练种子）、`MAPPO_ALPHA_IDLE`（奖励空闲项系数）、`MAPPO_ADV_MODE`（`gae`/`episode`）、`MAPPO_ACTION_DIST`（`gaussian`/`categorical`）、`MAPPO_RUN_TAG`。完整列表见 `config.py` 顶部注释。

## 复现口径

论文口径由三部分组成，缺一不可：

1. `MAPPO_STRICT=1`：网络 128-64-64、熵系数 0.01、MUC/batch/复用 6400/512/8、`α=10`、`w=5/1/5`、学习率 5e-5→2.5e-5→1e-5、critic 噪声向量（式 (24)）、23×23 运输矩阵。
2. `config.apply_paper_caliber()`：Min-Max 聚合（式 (18)）、仅任务侧 PDR 权重过 sigmoid（式 (16)）、任务候选为全池、任务在**指派时**释放下一段、SEAT 用式 (6) 的 EATP。
3. `caliber.json`：训练时落盘，评估时由 `_eval_saved.py` 等脚本自动恢复。

> 历史脚本里还有 `SCORE_AGG='wavg'`、`ACTION_DIST='categorical'`、`TASK_CANDIDATES_READY_ONLY=True` 等**本仓库自创的对照口径**，它们不是论文口径，只用于机制归因实验。

## 实验工况（scenario grid）

`experiments/` 默认不入库，但 **A5 三工况子集**已单独入库，可直接核查：

- `experiments/scenario_grid_A5/`：380300 / 380400 / 380500 三份冻结工况（`case.json`、见证、回执）、A5 生成/标定配置（`protocol.json`、`calibration.json`、`A5.lock.json`、`scenario_freeze.json`）、B6 批处理（`e2e6/`）及其运行脚本。说明见 [experiments/scenario_grid_A5/README_A5_CASES.md](experiments/scenario_grid_A5/README_A5_CASES.md)。
- `experiments/scenario_grid_A4/sequence_setup/`：上述工况的生成输入与 A4 冻结配置。
- 字节级校验：`python experiments/scenario_grid_A5/verify_cases.py`。
- `research_delivery/` 是独立仓库（工况生成、准入与开发留出模块），已发布在 <https://github.com/xiaojintao123/research_delivery>，需克隆到项目根目录：

  ```powershell
  git clone https://github.com/xiaojintao123/research_delivery.git research_delivery
  ```

其余实验产物、权重与依赖仍只保留在本地：

| 路径 | 内容 | 体积 |
| --- | --- | --- |
| `experiments/`（A5 子集之外） | 各轮实验的原始产物与快照 | ~11.6 GB |
| `models_*/` | 训练权重 | ~418 MB |
| `_pylib/` | 本地 vendored 的 numpy / matplotlib / Pillow 二进制依赖 | ~91 MB |
| `research_delivery/` | 独立仓库（不随主仓库分发，见上） | ~5.4 MB |

因此，仓库内可复现的是**代码、报告与三份冻结工况**；训练权重和其余实验产物需在本地生成，或另行提供。

## 引用

```bibtex
@article{li2025realtime,
  title   = {Real-Time Scheduling for Flexible Job Shop With AGVs Using Multiagent Reinforcement Learning and Deep Reinforcement Learning},
  author  = {Li et al.},
  journal = {IEEE Transactions on Systems, Man, and Cybernetics: Systems},
  year    = {2025}
}
```
