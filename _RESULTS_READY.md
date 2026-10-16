# 训练收尾汇总（自动生成）

- 生成时间：2026-10-16 14:29:29
- 链启动时间：2026-10-16 14:29:29
- 监控训练进程：0 个（无）
- 全部退出耗时：0 分 0 秒
- 对比基线快照：2026-10-15 23:15
- 汇总方式：进程退出后补跑汇总（2026-10-16 14:29:30）

## 结果总览

| 实验 | 进度 | 状态 | 训练最佳 | 周期评估历史最优 | 留出评估(前4实例) | 策略熵 task/machine/agv |
|---|---|---|---|---|---|---|
| eL0 | 3000/3000 | 已完成 | 5341 | 17878 (ep2700) | 29486 | 0.03/0.25/1.73 |
| eL1 | 3000/3000 | 已完成 | 6678 | 17880 (ep950) | 23301 | 0.03/0.27/1.85 |
| eM | 3000/3000 | 已完成 | 11180 | 28059 (ep1000) | 47027 | 0.03/0.25/1.77 |
| BD0 | 1500/1500 | 已完成 | 11616 | 25761 (ep900) | 47962 | 0.04/0.27/1.88 |
| BD2 | 1500/1500 | 已完成 | 7937 | 16746 (ep1050) | 39361 | 0.04/0.26/1.94 |

## 与基线对比（ep 增量 / 最佳值变化）

| 实验 | ep 基线→现在 | 增量 | 最佳 基线→现在 | 是否改进 |
|---|---|---|---|---|
| eL0 | 2860→3000 | +140 | 5341→5341 | 持平 |
| eL1 | 2860→3000 | +140 | 6678→6678 | 持平 |
| eM | 2580→3000 | +420 | 11180→11180 | 持平 |
| BD0 | 840→1500 | +660 | 11616→11616 | 持平 |
| BD2 | 850→1500 | +650 | 7937→7937 | 持平 |

## 模型与日志位置

| 实验 | 模型目录 | 含 best/ | 日志最后写入 | 日志大小 |
|---|---|---|---|---|
| eL0 | models_legacy3000_wavg_disAg0.025JRP0.03_swL0 | 是 | 2026-10-16 00:20:28 | 43.9 KB |
| eL1 | models_legacy3000_wavg_disAg0.025JRP0.03_swL1 | 是 | 2026-10-16 00:17:40 | 43.7 KB |
| eM | models_legacy3000_wavg_disAg0.05JRP0.03_swM | 是 | 2026-10-16 01:52:08 | 43.7 KB |
| BD0 | models_legacy1500_wavg_disAg0.05JRP0.03_swBD0 | 是 | 2026-10-16 12:47:20 | 23.4 KB |
| BD2 | models_legacy1500_wavg_disAg0.025JRP0.03_swBD2 | 是 | 2026-10-16 12:43:07 | 23.3 KB |

## 收尾细节

### eL0 —— 已完成

- 留出评估实例明细：[34168, 36888, 22483, 24404]
- 权重保存于：`C:\Users\15971\Doubao\chats\2026-09-28\new-chat\fjsp_agv\models_legacy3000_wavg_disAg0.025JRP0.03_swL0`
- Table III 自检：已产出
- 日志报错：无
- 复现/复核命令：`python _ablate_decode.py --agg wavg --no-verify models_legacy3000_wavg_disAg0.025JRP0.03_swL0`

### eL1 —— 已完成

- 留出评估实例明细：[21237, 23307, 22124, 26534]
- 权重保存于：`C:\Users\15971\Doubao\chats\2026-09-28\new-chat\fjsp_agv\models_legacy3000_wavg_disAg0.025JRP0.03_swL1`
- Table III 自检：已产出
- 日志报错：无
- 复现/复核命令：`python _ablate_decode.py --agg wavg --no-verify models_legacy3000_wavg_disAg0.025JRP0.03_swL1`

### eM —— 已完成

- 留出评估实例明细：[44862, 45976, 37398, 59869]
- 权重保存于：`C:\Users\15971\Doubao\chats\2026-09-28\new-chat\fjsp_agv\models_legacy3000_wavg_disAg0.05JRP0.03_swM`
- Table III 自检：已产出
- 日志报错：无
- 复现/复核命令：`python _ablate_decode.py --agg wavg --no-verify models_legacy3000_wavg_disAg0.05JRP0.03_swM`

### BD0 —— 已完成

- 留出评估实例明细：[63950, 49101, 16439, 62357]
- 权重保存于：`C:\Users\15971\Doubao\chats\2026-09-28\new-chat\fjsp_agv\models_legacy1500_wavg_disAg0.05JRP0.03_swBD0`
- Table III 自检：已产出
- 日志报错：无
- 复现/复核命令：`python _ablate_decode.py --agg wavg --no-verify models_legacy1500_wavg_disAg0.05JRP0.03_swBD0`

### BD2 —— 已完成

- 留出评估实例明细：[14557, 29522, 29820, 83544]
- 权重保存于：`C:\Users\15971\Doubao\chats\2026-09-28\new-chat\fjsp_agv\models_legacy1500_wavg_disAg0.025JRP0.03_swBD2`
- Table III 自检：已产出
- 日志报错：无
- 复现/复核命令：`python _ablate_decode.py --agg wavg --no-verify models_legacy1500_wavg_disAg0.025JRP0.03_swBD2`

---

本文件由 `_finish_chain.py` 在 5 个训练进程退出后自动生成；
链自身的运行记录见 `logs_sweep/_finish_chain.log`。
