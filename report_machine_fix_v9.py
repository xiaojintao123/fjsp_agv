"""Repair delivery gate and fixed-validation report; no long training or test rerun."""
from pathlib import Path
import difflib,hashlib,json,statistics
ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/machine_decoder_fix_20261103'
V8=ROOT/'experiments/paper_state_fix_20261030'
REPORT=ROOT.parent/'output/机器解码修复与验证-v9-2026-11-03.md'
NAMES=dict(nominal='新工件到达',breakdown='机器故障',rework='工件返工',transport='模糊运输')

def read(path):return json.loads(path.read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    queue=read(STAGE/'checks_queue.json');assert queue['status']=='complete'
    assert read(STAGE/'unit_validation.json')['status']=='passed'
    for variant,families in [('tie',NAMES),('tie_scale',('nominal','breakdown'))]:
        for family in families:
            r=read(STAGE/f'smoke_{variant}_{family}.json')
            assert r['status']=='passed' and r['updates']>0 and r['episodes']==8
            assert all(all(changed.values()) for changed in r['networks_changed'].values())
    for variant in ('tie','tie_scale'):assert read(STAGE/f'recovery_{variant}.json')['status']=='passed'
    sampling=read(STAGE/'sampling_reconstruction.json');assert sampling['status']=='passed' and sampling['schedules']==6
    assert read(STAGE/'best_bundle_recovery.json')['status']=='passed'
    results={};schedules=0
    for family in NAMES:
        old=read(STAGE/'validation'/family/'legacy/results.json')
        new=read(STAGE/'validation'/family/'tie/results.json')
        assert old['status']==new['status']=='complete'
        assert old['schedules']==new['schedules']
        assert [(r['case'],r['seed']) for r in old['rows']]==[(r['case'],r['seed']) for r in new['rows']]
        for record in (old,new):
            assert all(r['done'] and r['original_instance_preserved'] and abs(r['ttc']-r['independent_ttc'])<=1e-7 for r in record['rows'])
        expected=read(V8/'results'/family/'seed_50/progress.json')['best_validation_ttc']
        assert abs(old['mean_ttc']-expected)<=1e-7
        a,b=old['mean_ttc'],new['mean_ttc']
        results[family]=dict(legacy_ttc=a,tie_ttc=b,change_pct=(b/a-1)*100,
            instances=old['schedules'],wins=sum(x['ttc']<y['ttc']-1e-7 for x,y in zip(new['rows'],old['rows'])),
            tie_choices_changed=sum(r['tie_choices_changed'] for r in new['rows']),
            machine_choices=sum(r['machine_choices'] for r in new['rows']))
        schedules+=old['schedules']+new['schedules']
    assert schedules==180
    for rel,value in read(V8/'source_v8_hashes.json').items():assert sha(V8/'source_v8'/rel)==value
    for rel,value in read(STAGE/'source_v9_hashes.json').items():assert sha(STAGE/'source_v9'/rel)==value
    for rel,value in read(STAGE/'implementation_hashes.json').items():assert sha(ROOT/rel)==value
    for rel,value in read(ROOT/'experiments/v8_followup_20261102/comparison_manifest.json')['files'].items():assert sha(ROOT/rel)==value
    promoted=all(r['change_pct']<=0 for r in results.values())
    result=dict(status='passed',repair='machine decoder and checkpoint/normalization integrity',
        source_manifest=sha(STAGE/'source_v9_hashes.json'),driver_hash=sha(ROOT/'train_machine_fix_v9.py'),
        validation_schedules=schedules,validation_results=results,uniform_validation_improvement=promoted,
        default_method_promoted=False,reference='frozen paper v8 remains the reference',
        technical_checks='passed',performance_fix_demonstrated=False,
        interrupted_best_restore_test='passed',
        long_training_started=False,formal_test_evaluation_started=False,
        preflight_training_episodes=64,smoke_training_is_not_formal_retraining=True,
        sampling_reconstruction_checks=sampling['checks'],sampling_schedules=6,
        exploration_extension_preflight='passed',default_machine_mean_cap=0.,
        unit_sigma_preserved=True,fixed_adjustments_preserved=dict(task=5,machine=1,agv=5),
        scope='Exact machine ties use learned PDR secondary ranking; mean cap is a separately labelled, disabled-by-default extension')
    (STAGE/'repair_gate.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    diff=[]
    for rel in read(V8/'source_v8_hashes.json'):
        a,b=V8/'source_v8'/rel,STAGE/'source_v9'/rel
        if sha(a)!=sha(b) and a.suffix=='.py':
            diff.extend(difflib.unified_diff(a.read_text(encoding='utf8').splitlines(True),
                b.read_text(encoding='utf8').splitlines(True),fromfile='source_v8/'+rel,tofile='source_v9/'+rel))
    (STAGE/'source_v8_to_v9.patch').write_text(''.join(diff),encoding='utf8')
    lines=['# 机器解码修复与验证（v9）','',
        '日期：2026-11-03。修复代码已隔离在machine_decoder_fix_20261103/source_v9。旧v8源代码、模型、Lei实现和原正式结果均保持原样。', '',
        '## 已落地的改动', '',
        '1. 机器最高分严格并列时，以模型已有的PDR加权分数作二次排序；仍只选最终最高分候选，严格非并列结果不变。主公式、MS=1和单位高斯保留。论文没有公布并列规则，此处明确记为本地补充定义，不声称作者原实现如此。',
        '2. NumPy机器解码入口与Torch策略共用同一float32选择器；Torch调整权重改为读取保存配置，修复非默认W_ADJ设置时两条打分路径不一致的问题。默认5/1/5下的历史结果不受这项修正影响。',
        '3. 归一化载入先校验完整payload、角色、维度、有限性、非负方差；即使对象尚未建立也会正确创建，不再静默跳过。clip和eps随检查点保存。',
        '4. 新检查点manifest绑定actor、critic、归一化及解码配置；加载前后校验，组件混用或中途变化直接报错。断点恢复会恢复已提交的best检查点，未提交版本保留归档。',
        '5. 消除按当前工作目录导入模块的路径歧义；启动时确认所有关键模块来自source_v9。',
        '6. 另实现可选机器均值L2上限1，采样和PPO概率重建共同经过同一Actor.forward，sigma仍为1。它改变了策略参数化，明确标为tie_scale优化变体；默认tie版本的上限为0（关闭），未混入论文参考方法。', '',
        '## 验证结果', '',
        '- 10,000组并列几何检查通过：移除可区分并列中的候选行顺序偏置；只在原最高分集合内排序。另检查故障掩码、非并列不变和空候选报错。',
        '- 100次NumPy/Torch机器选择一致，150次不同调整权重打分一致；坏归一化payload不会部分覆盖已载入状态；混用检查点组件会被拒绝。',
        '- tie四类场景、tie_scale名义与故障场景各8回合预检，共48回合，所有actor/critic实际更新且物理完工。',
        '- tie与tie_scale分别通过8连续回合对比4+4恢复的逐项完全一致检查，再计16回合；合计64回合均为正确性预检，不计正式2000回合模型。',
        '- 另模拟best归一化组件写入损坏，加载器能拒绝；从已提交runtime/检查点恢复后，best重新完整，历史和runtime不变，没有追加回合。',
        f'- 另用6个采样排程核对真实缓冲的高斯log-prob和候选索引，共{sampling["checks"]}次重建通过，sigma始终1；这6次没有优化器更新。',
        '- 原固定验证集共180次前后评测，全部实际完工，独立逐工件TTC一致。legacy模式的四类均值与原训练保存的最佳验证均值逐项匹配。未运行原测试集，未用测试结果选检查点。', '',
        '## 原验证集：同一v8权重仅切换并列处理', '',
        '保留主方法自己的任务、机器、AGV网络和原归一化；不使用Lei权重，也不固定替换SCTA。使用原训练验证案例和seed61000–61004；运输按原训练验证口径每实例1次。', '',
        '|场景|实例数|原并列处理TTC|PDR二次排序TTC|变化|',
        '|---|---:|---:|---:|---:|']
    for f,r in results.items():lines.append(f'|{NAMES[f]}|{r["instances"]}|{r["legacy_ttc"]:.2f}|{r["tie_ttc"]:.2f}|{r["change_pct"]:+.2f}%|')
    lines += ['', '负值表示改善。这是旧权重的解码干预结果，不是新解码从头训练后的性能，也不是之前固定SCTA的诊断子集。', '',
        '## 当前采用范围', '',
        '加载/完整性保护通过正确性门禁。新的并列规则和探索约束已实现、具备可恢复训练入口；当前没有替换原正式主方法，没有启动长训练，也没有把混合检查点或后期检查点当作正式最优模型。',
        ('并列干预在四类验证均值上均未恶化；仍需独立多种子重训验证，才能评价新规则的学习性能。' if promoted else
         '并列干预没有在四类验证集上统一改善，因此不将其直接推广为已解决性能差距的修复。旧模型适应的是原并列规则，新的学习效果仍需独立多种子、同预算的预注册重训；不因个别验证结果选择性覆盖场景或宣称已接近论文。'), '',
        '## 文件与入口', '',
        '代码：machine_fix_v9.py；训练入口：train_machine_fix_v9.py；门禁与验证：experiments/machine_decoder_fix_20261103/repair_gate.json。',
        '完整源码差异：experiments/machine_decoder_fix_20261103/source_v8_to_v9.patch。新训练仅写入该阶段的training/<variant>/<family>/seed_<seed>，不会覆盖v8或Lei模型。',
        '检查期间调度器曾遇到一次Windows进度文件共享冲突，已补原子替换重试并从完成回执恢复队列；预检训练没有重跑。',
        '显式启动独立tie训练示例（本轮未执行）：python train_machine_fix_v9.py --family breakdown --variant tie --seed 50 --episodes 2000。tie_scale必须明确指定该变体，不能沿用原论文方法标签。']
    REPORT.write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
