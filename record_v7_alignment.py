"""Record provenance, a reviewable patch and the live protocol without changing results."""
from pathlib import Path
import difflib, hashlib, json, shutil
ROOT=Path(__file__).resolve().parent; STAGE=ROOT/'experiments/reference_alignment_20261029'

def main():
    old=ROOT/'experiments/paper_execution_fix_20261029/source_v6'
    names=['config.py','env/machine.py','env/shop_env.py','env/rescheduling.py',
           'agent/state_action.py','composite_pdr.py','train_mappo.py','compare_execution_v6.py']
    patch=[]
    for name in names:
        patch.extend(difflib.unified_diff((old/name).read_text(encoding='utf8').splitlines(True),
            (ROOT/name).read_text(encoding='utf8').splitlines(True),fromfile='v6/'+name,tofile='v7/'+name))
    for name in ['paper_v7_protocol.py','paper_v7_experiment.py','paper_v7_definitions.json','tests/test_paper_v7.py']:
        patch.extend(difflib.unified_diff([], (ROOT/name).read_text(encoding='utf8').splitlines(True),
            fromfile='/dev/null',tofile='v7/'+name))
    (ROOT.parent/'output/参考代码对齐改动-2026-10-29.patch').write_text(''.join(patch),encoding='utf8')
    target=STAGE/'orchestration_source'; target.mkdir(exist_ok=True)
    for name in ['run_paper_v7.py','summarize_paper_v7.py','record_v7_alignment.py','training_dashboard.py','training_dashboard.html']:
        shutil.copy2(ROOT/name,target/name)
    (STAGE/'orchestration_hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in target.iterdir() if p.is_file()},indent=2),encoding='utf8')
    report='''# 参考相近代码后的论文复现方案与改动

本次已实现v7实验分支并启动自动流程。它是对公开论文的重建实现，未取得作者原始代码；不能把相近仓库直接当作作者答案。

## 采用了什么

参考仓库：[farhanhanafi/skripsi](https://github.com/farhanhanafi/skripsi/tree/006aff77202c330700c12e41fd99b832410d4d7f)，固定提交006aff77202c330700c12e41fd99b832410d4d7f。本地只保存并检查七个源码/配置文件，未安装或运行该仓库。MIT许可证和逐文件哈希已保存。

1. **机器按实际送达FCFS服务**。参考代码在event_manager.py处理送达事件后才向机器队列追加工件；本项目新增实际到达顺序记录，已到达的工件可被空闲机器加工，不再因更早指派、尚未送达的工件占据队首而等待。提前分配仍保留在input_buffer中，用于CTM、重调度和资源预订；没有删除论文的提前分配机制。
2. **解码的排除顺序与Algorithm 1一致**。任务和机器均先计算完整候选集的规则归一化、加权和及固定调整，再在最终选择时排除不可用候选。被排除的真实候选与批处理补齐行使用不同标记，防止补齐数据进入归一化。
3. **SF5统计全部同类型机器**。利用率、CTM和DPT统计覆盖故障候选，并保留故障机比例；实际动作始终不能选故障机。

第一项是有独立实现支持的FCFS解释，公开正文同时描述了提前向输入缓冲分配，无法唯一证明作者实际排队语义。它在查看新对照成绩前选定，并保留原分配顺序FCFS做完整配对对照。第二、三项有Algorithm 1和Table II的直接依据。

## 保留论文方法，未加入相近仓库的扩展

沿用三个智能体、5/3/3维规则权重、仅任务权重Sigmoid、固定调整5/1/5、完整提前释放任务池、AGV FAFS及真实取料等待、TTC目标、6400条累计更新、512批大小、8次更新、128/64/64网络、标准差1、PopArt、GAE、每100回合更新critic噪声和补充材料23×23运输矩阵。

没有引入相近仓库的上层Objective Agent、能耗目标、lambda混合，以及机器/车辆权重Sigmoid。CR分母、EATP公式索引、SEAT符号、110.5秒配送均值等既有解释继续明确记录，未通过论文成绩反推参数。

## 自动运行顺序

1. 冻结source_v7及逐文件哈希，保存改动补丁；旧v6源码、最佳模型和正式结果另存保护哈希。
2. 运行36项单元测试。
3. 四类场景各进行8回合预检，总计32回合；核对全部完工、奖励恒等式、归一化有限以及actor/critic权重实际变化。这些短训成绩不作为正式论文对比。
4. Table IV覆盖12组设置×每组5个实例。两种FCFS方式、三种纯规则候选范围（全池、就绪优先、只派就绪并等待），每种十个规则；全池另做固定解码和原v6模型迁移评估，共3840次排程。
5. 对照要求同实例指纹一致，全部完工，最终TTC独立重算一致；其中660次原分配FCFS对照须复现原v6正式成绩。迁移评估不冒充新训练成绩。
6. 上述检查通过后，四类场景每类重新训练seed50一个模型、各2000回合，最多同时运行两类。沿用实际到达FCFS和完整任务池；固定验证集每100回合选模，测试集不参与选模。
7. 自动完成Table IV和Fig.7相关评估，模糊运输每实例5次重复，先平均同实例TTC、再按式26逐实例算SP。额外报告同一新模型面对三种基线候选范围的Table IV结果。

没有以“更接近论文SP”作为通过条件或版本选择条件；训练最终成绩尚未产生。若有检查失败，流程记录原因并停止，不把未完工的低TTC计为有效成绩。

## 实时查看与结果位置

新页面：http://127.0.0.1:44758/?family=nominal 。检查、对照完成后会自动切换到正式训练曲线。该页面仅在本机后台服务运行时可用。

实验目录：experiments/reference_alignment_20261029。
定义：source_v7/paper_v7_definitions.json。
当前进度：pipeline_status.json、comparison_status.json、各场景results/*/seed_50/progress.json。
对照汇总：comparison_summary.json（完成后生成）。
最终结果：summary_v7.json、validation_v7.json（全部训练及评估完成后生成）。
最终报告：output/参考代码对齐后的正式实验-2026-10-29.md（完成后生成）。

## 仍然无法承诺的事项

作者的随机实例、精确候选范围和仿真实现未公开给本项目；实际到达FCFS也只是明确披露的实现解释。我们会如实报告与论文的数值差距，不保证一次重训就接近，也不会通过改变分母、隐藏不利规则、使用测试集选模型来缩小差距。
'''
    (ROOT.parent/'output/参考代码对齐实施记录-2026-10-29.md').write_text(report,encoding='utf8')
    print('Protocol report, review patch and orchestration snapshot saved.')

if __name__=='__main__':main()
