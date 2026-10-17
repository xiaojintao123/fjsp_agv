# 训练收尾汇总（自动生成）

- 生成时间：2026-10-17 12:56:17
- 链启动时间：2026-10-17 10:59:11
- 监控训练进程：2 个（PID 44192, PID 48352）
- 全部退出耗时：117 分 6 秒
- 对比基线快照：2026-10-15 23:15
- 汇总方式：训练进程全部退出后自动汇总

## 结果总览

| 实验 | 进度 | 状态 | 训练最佳 | 周期评估历史最优 | 留出评估(前4实例) | 策略熵 task/machine/agv |
|---|---|---|---|---|---|---|
| paperRR1S2 | 600/600 | 已完成 | 18738 | 82498 (ep350) | 100301 | 1.38/0.42/1.78 |
| paper600S3 | 600/600 | 已完成 | 28962 | 98077 (ep500) | 151206 | 1.02/0.40/1.75 |

## 与基线对比（ep 增量 / 最佳值变化）

| 实验 | ep 基线→现在 | 增量 | 最佳 基线→现在 | 是否改进 |
|---|---|---|---|---|
| paperRR1S2 | - | - | - | 基线无记录 |
| paper600S3 | - | - | - | 基线无记录 |

## 模型与日志位置

| 实验 | 模型目录 | 含 best/ | 日志最后写入 | 日志大小 |
|---|---|---|---|---|
| paperRR1S2 | models_paper600_softminmax_paperRR1S2 | 是 | 2026-10-17 12:53:39 | 11.2 KB |
| paper600S3 | models_paper600_softminmax_paper600S3 | 是 | 2026-10-17 12:55:11 | 11.3 KB |

## 收尾细节

### paperRR1S2 —— 已完成

- 留出评估实例明细：[100672, 70076, 81376, 149077]
- 权重保存于：`C:\Users\15971\Doubao\chats\2026-09-28\new-chat\fjsp_agv\models_paper600_softminmax_paperRR1S2`
- Table III 自检：已产出
- 日志报错：无
- 复现/复核命令：`python _ablate_decode.py --agg wavg --no-verify models_paper600_softminmax_paperRR1S2`

### paper600S3 —— 已完成

- 留出评估实例明细：[88514, 109147, 109007, 298153]
- 权重保存于：`C:\Users\15971\Doubao\chats\2026-09-28\new-chat\fjsp_agv\models_paper600_softminmax_paper600S3`
- Table III 自检：已产出
- 日志报错：无
- 复现/复核命令：`python _ablate_decode.py --agg wavg --no-verify models_paper600_softminmax_paper600S3`

---

本文件由 `_finish_chain.py` 在 5 个训练进程退出后自动生成；
链自身的运行记录见 `logs_sweep/_finish_chain.log`。
