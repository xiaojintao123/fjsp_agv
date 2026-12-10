# A5 三工况：380300 / 380400 / 380500

本目录是 `experiments/scenario_grid_A5` 的**最小可核查子集**：三份冻结开发工况（输入 + 见证）、生成/标定配置，以及 A5 与 B6 批处理的运行脚本。完整实验目录（`e2e6/runs/` 等约 776 MB 过程产物）仍保留在本地，未入库。

## 1. 三份工况

| 工况 | 输入文件 | sha256 | A5 口径 TWT |
| --- | --- | --- | ---: |
| 380300 | `development/proposed/380300/case.json` | `8213c8e7…4b0b8d` | 1,561.00 |
| 380400 | `development/proposed/380400/case.json` | `7a8eb634…d1a75` | 5,744.00 |
| 380500 | `development/proposed/380500/case.json` | `efed5fd8…278ad` | 6,612.00 |

完整哈希见 `scenario_freeze.json`，字节级校验脚本见 `verify_cases.py`。

每份工况目录下的四个文件：

| 文件 | 含义 |
| --- | --- |
| `case.json` | 冻结输入（订单、工序、设备、班组、日历、节点） |
| `witness.jsonl.gz` | A5 执行器回放生成的物理见证（逐记录） |
| `witness_setup.jsonl.gz` | 换型/准备段见证 |
| `receipt.json` | 该工况的标定回执（资源审计摘要） |

## 2. 生成链路

```
scenario_grid_A4/sequence_setup/source_workbook.xlsx   (冻结 A4 工作簿)
        │  A4 protocol / A4.setup.lock / probe 决策
        ▼
scenario_grid_A5/run_a5.py + protocol.json              (设备台数、班组人数、负载 12/24)
        │  产能变体：capacity_variant.xlsx
        ▼
calibration.json  →  development/proposed/<case>/       (三份工况 + 见证 + 回执)
        │
        ├─ scenario_freeze.json   记录三份 case.json 的 sha256
        └─ A5.lock.json           锁定 A4 输入 + A5 配置/脚本 + M1 决策
```

- `protocol.json`：12 类设备台数、提案/回退班组人数、负载 `[12, 24]`、利用率口径、验收门槛（探针 ≥10/20 票）。
- `calibration.json`：标定尝试与结果（按提案/回退两级）。
- `decision.json`：A5 探针最终判定（`probe_failed`，训练资格保持锁定）。
- `A5.lock.json`：把上述文件与 A4 输入、M1 决策一并做 sha256 锁定。
- `scenario_grid_M1_20261208/decision.json`：设备台数标定来源（被 A5 锁定）。

## 3. B6 批处理（e2e6）

`e2e6/` 是对这三份工况的批处理实验：4 个起点（B3/EDD/R0/random）× 5 个配对 seed × 4 个预算（50/100/200/300），共 60 条逻辑 walk、55 条物理 walk。

| 文件 | 含义 |
| --- | --- |
| `protocol.json` | 案例、起点、seed、预算、配对门槛与判定口径 |
| `lock.json` | 冻结依赖的完整 sha256 清单（含 A4/A5/e2e3/e2e4/frontier_search 等） |
| `run_b6.py` | 批处理主程序（可断点续跑，写入 `runs/`） |
| `engine_b6.py` | 单条 walk 的退火引擎（M9 邻域、惩罚、Metropolis） |
| `verify_and_report.py` | 独立复核与报告生成 |
| `decision.json` / `report.md` / `status.json` | 本轮判定：学习型初始化未能通过配对门槛（训练回合 0，正式测试案例读取 0） |
| `budget_curve.csv`、`first_target.csv`、`paired_100_vs_300.csv`、`*.png` | 预算曲线、首次达标、配对对比与图 |

## 4. 依赖与运行

### 4.1 依赖

```powershell
git clone https://github.com/xiaojintao123/fjsp_agv.git
cd fjsp_agv
git clone https://github.com/xiaojintao123/research_delivery.git research_delivery
pip install -r requirements.txt
```

`research_delivery/` 必须位于项目根目录下（脚本通过 `research_delivery.src.*` 导入工况生成与准入模块）。它在 `.gitignore` 中，不会被主仓库跟踪。

### 4.2 校验冻结文件

```powershell
python experiments/scenario_grid_A5/verify_cases.py
# 期望：三份清单全部 ok、missing=0、mismatch=0，末尾 PASS
```

### 4.3 运行

```powershell
# A5 标定（已封印：decision.json 存在时脚本会直接退出）
python experiments/scenario_grid_A5/run_a5.py

# B6 三工况批处理（重跑会写入 e2e6/runs/，约数十 GB·分钟）
python experiments/scenario_grid_A5/e2e6/run_b6.py

# 只做独立复核与报告（读取已有 runs/）
python experiments/scenario_grid_A5/e2e6/verify_and_report.py
```

> `run_a5.py` 与 `run_b6.py` 都带封印逻辑：重新生成会改变 `scenario_freeze.json` / `decision.json` 的哈希，必须先在完整工作区中清理对应产物；本仓库保留的是**已封印的最终状态**，用于核查与复算。

## 5. 未入库内容

| 路径 | 内容 | 体积 |
| --- | --- | --- |
| `experiments/scenario_grid_A5/e2e6/runs/` | 每 walk 的 `progress.json` / `result.json`（可复算证据） | ~90 MB |
| `experiments/scenario_grid_A5/e2e3/scorer/*_features.json` | B3 打分器的候选特征转储 | ~15 MB |
| `experiments/scenario_grid_A5/e2e5/`、`frontier_search*/runs/` | 其他轮的中间产物 | 余下约 600 MB |
| `models_*/`、`_pylib/` | 权重与本机依赖 | 见根目录 README |

本子集已覆盖 `A5.lock.json` 与 `e2e6/lock.json` 中**全部**冻结文件，因此哈希校验与判定口径可以完整复核；`runs/` 仅影响逐 walk 证据的重放，不影响锁校验。
