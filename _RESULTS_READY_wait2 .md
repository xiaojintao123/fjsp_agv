# 训练收尾汇总（自动生成）

- 生成时间：2026-10-18 14:17:01
- 链启动时间：2026-10-17 22:29:47
- 监控训练进程：2 个（PID 96696, PID 95776）
- 全部退出耗时：947 分 13 秒
- 对比基线快照：2026-10-15 23:15
- 汇总方式：训练进程全部退出后自动汇总

## 结果总览

| 实验 | 进度 | 状态 | 训练最佳 | 周期评估历史最优 | 留出评估(前4实例) | 策略熵 task/machine/agv |
|---|---|---|---|---|---|---|
| RR1waitS22 | 600/600 | 已完成 | 16469 | 56599 (ep475) | 76536 | 1.19/0.39/1.66 |
| RR1waitS23 | 600/600 | 已完成 | 16842 | 48450 (ep475) | 68817 | 1.73/0.49/1.68 |

## 与基线对比（ep 增量 / 最佳值变化）

| 实验 | ep 基线→现在 | 增量 | 最佳 基线→现在 | 是否改进 |
|---|---|---|---|---|
| RR1waitS22 | - | - | - | 基线无记录 |
| RR1waitS23 | - | - | - | 基线无记录 |

## 模型与日志位置

| 实验 | 模型目录 | 含 best/ | 日志最后写入 | 日志大小 |
|---|---|---|---|---|
| RR1waitS22 | models_paper600_softminmax_RR1waitS22 | 是 | 2026-10-18 14:15:04 | 12.8 KB |
| RR1waitS23 | models_paper600_softminmax_RR1waitS23 | 是 | 2026-10-18 14:09:42 | 12.8 KB |

## 收尾细节

### RR1waitS22 —— 已完成

- 留出评估实例明细：[43527, 43618, 76286, 142713]
- 权重保存于：`C:\Users\15971\Doubao\chats\2026-09-28\new-chat\fjsp_agv\models_paper600_softminmax_RR1waitS22`
- Table III 自检：已产出
- 日志报错：无
- 复现/复核命令：`python _ablate_decode.py --agg wavg --no-verify models_paper600_softminmax_RR1waitS22`

### RR1waitS23 —— 已完成

- 留出评估实例明细：[59520, 47506, 61363, 106878]
- 权重保存于：`C:\Users\15971\Doubao\chats\2026-09-28\new-chat\fjsp_agv\models_paper600_softminmax_RR1waitS23`
- Table III 自检：已产出
- 日志报错：无
- 复现/复核命令：`python _ablate_decode.py --agg wavg --no-verify models_paper600_softminmax_RR1waitS23`

---

本文件由 `_finish_chain.py` 在 5 个训练进程退出后自动生成；
链自身的运行记录见 `logs_sweep/_finish_chain.log`。
