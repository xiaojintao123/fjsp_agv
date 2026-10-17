# 训练收尾汇总（自动生成）

- 生成时间：2026-10-17 21:17:54
- 链启动时间：2026-10-17 16:07:25
- 监控训练进程：2 个（PID 89432, PID 89524）
- 全部退出耗时：310 分 28 秒
- 对比基线快照：2026-10-15 23:15
- 汇总方式：训练进程全部退出后自动汇总

## 结果总览

| 实验 | 进度 | 状态 | 训练最佳 | 周期评估历史最优 | 留出评估(前4实例) | 策略熵 task/machine/agv |
|---|---|---|---|---|---|---|
| RR1waitS20 | 600/600 | 已完成 | 21402 | 77800 (ep550) | 88363 | 1.50/0.40/1.69 |
| RR1waitS21 | 600/600 | 已完成 | 20682 | 53954 (ep450) | 77538 | 1.41/0.40/1.73 |

## 与基线对比（ep 增量 / 最佳值变化）

| 实验 | ep 基线→现在 | 增量 | 最佳 基线→现在 | 是否改进 |
|---|---|---|---|---|
| RR1waitS20 | - | - | - | 基线无记录 |
| RR1waitS21 | - | - | - | 基线无记录 |

## 模型与日志位置

| 实验 | 模型目录 | 含 best/ | 日志最后写入 | 日志大小 |
|---|---|---|---|---|
| RR1waitS20 | models_paper600_softminmax_RR1waitS20 | 是 | 2026-10-17 21:15:54 | 11.5 KB |
| RR1waitS21 | models_paper600_softminmax_RR1waitS21 | 是 | 2026-10-17 21:14:55 | 11.3 KB |

## 收尾细节

### RR1waitS20 —— 已完成

- 留出评估实例明细：[59571, 86190, 112836, 94854]
- 权重保存于：`C:\Users\15971\Doubao\chats\2026-09-28\new-chat\fjsp_agv\models_paper600_softminmax_RR1waitS20`
- Table III 自检：已产出
- 日志报错：无
- 复现/复核命令：`python _ablate_decode.py --agg wavg --no-verify models_paper600_softminmax_RR1waitS20`

### RR1waitS21 —— 已完成

- 留出评估实例明细：[65585, 54793, 68112, 121659]
- 权重保存于：`C:\Users\15971\Doubao\chats\2026-09-28\new-chat\fjsp_agv\models_paper600_softminmax_RR1waitS21`
- Table III 自检：已产出
- 日志报错：无
- 复现/复核命令：`python _ablate_decode.py --agg wavg --no-verify models_paper600_softminmax_RR1waitS21`

---

本文件由 `_finish_chain.py` 在 5 个训练进程退出后自动生成；
链自身的运行记录见 `logs_sweep/_finish_chain.log`。
