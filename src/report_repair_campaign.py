"""Generate evidence-linked tables/plots only from audited completed batches."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from score_repair_results import summarize, resolve_run


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batch', action='append', required=True, help='label=directory')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__).with_name('score_repair_results.py'), a.output / 'scoring_executed.py')
    reports = {}; data = {}
    for arg in a.batch:
        label, path = arg.split('=', 1)
        batch = Path(path)
        reports[label] = summarize(batch)
        rows = json.loads((batch / 'results.json').read_text())
        data[label] = rows
        target = a.output / label
        target.mkdir(exist_ok=True)
        for name in ['design.json', 'protocol.json', 'results.json', 'attempts.json']:
            shutil.copy2(batch / name, target / name)
        (target / 'audit_summary.json').write_text(json.dumps(reports[label], indent=2), encoding='utf-8')
        table = []
        for r in rows:
            c = r['case']
            run = resolve_run(batch, r)
            d = json.loads((run / 'diagnosis_v4.json').read_text())
            table.append({'case': r['case_id'], 'scenario': c['scenario'], 'weather': c['weather'], 'speed_kmh': c['speed'],
                'map': c['map'], 'controller': c['controller'], 'oracle': bool(c.get('oracle')),
                'status': r['status'], 'task_success': r['task_success'], 'collision': r['collision'],
                'diagnosis': ';'.join(d['suspected_modules']), 'archive_run': batch.name + '/' + r['case_id'] + '/' + run.name})
            evidence = target / 'diagnoses' / r['case_id']
            evidence.mkdir(parents=True, exist_ok=True)
            for n in ['summary.json', 'diagnosis_v4.json', 'collisions.json', 'config.json']:
                shutil.copy2(run / n, evidence / n)
        with (target / 'results.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader(); writer.writerows(table)
    training = json.loads((a.root / 'outputs/repair_training_audit_20261105.json').read_text())
    (a.output / 'training_audit.json').write_text(json.dumps(training, indent=2), encoding='utf-8')
    train = a.root / 'training_runs/curriculum_repair_20261105'
    for name in ['experiment.json', 'curriculum/results.csv', 'curriculum/args.yaml', 'curriculum/results.png']:
        shutil.copy2(train / name, a.output / ('training_' + Path(name).name))
    shutil.copy2(train / 'trainer_snapshot.py', a.output / 'training_executed_trainer.py')
    lines = ['# 修复、独立驾驶与自动定位验证', '',
        '最终候选是单份 curriculum_best.pt，同一权重用于晴天和雨天。原始、晴天专用、雨天专用模型保留作历史对照；旧混合模型保留为失败基线。没有按天气切换或模型投票。', '',
        '本轮新增800张同步实例掩码标注图：Town01训练600、验证100，Town03确认100。重放旧训练760和验证240，训练/验证共1360/340；完整50轮，仅以验证集选模。未训练驾驶策略。', '',
        '## 实际运行与审计', '', '|阶段|有效试验|任务成功|碰撞试验|状态分布|', '|---|---:|---:|---:|---|']
    for label, report in reports.items():
        lines.append(f'|{label}|{report["valid"]}|{report["task_success"]}|{report["collision_trials"]}|{report["status_counts"]}|')
    lines += ['', '所有有效失败均保留。脚本退出0仅表示试验有效；碰撞、超时、离路不算任务成功。每帧RGB/实例相机/日志帧号、天气读回、模型与程序哈希、采样RGB/标签哈希均审计。运行异常及重试见各阶段attempts.json。', '',
        '沿用历史70米路线达到68米的完成判据（97.14%），没有宣称达到提案98%门限。静止车辆任务要求连续20个采样点车速低于0.2m/s且障碍纵向距离大于3米；其safe_stop不算路线完成。', '',
        '## 模型与控制分离对照', '', '|模型|控制|天气|速度km/h|结果|', '|---|---|---|---:|---|']
    for r in data.get('ablation', []):
        c = r['case']; model = 'old_mixed' if 'mixed_weather' in c['weights'] else 'curriculum'
        lines.append(f'|{model}|{c["controller"]}|{c["weather"]}|{c["speed"]}|{r["status"]}|')
    lines += ['', '上述消融中的reference保留逐帧中心点规则；footprint检查估计车身边界与1.15米半宽走廊相交，并保持危险0.75秒。普通控制仅接收YOLO框、估计几何和自身速度；地图/自身位置用于转向。真值仅供场景生成、事后评价和明确标记的诊断oracle。', '',
        '中心规则加同样0.75秒保持的hold对照在自然碰撞自动复现中单列，可区分车身规则与单纯保持时间。真实模型修复的成绩与真值替换分别统计。', '',
        '## 晚触发行人失败与第二版修复', '',
        '第一版footprint在30次主矩阵全部通过后，仍在S04晴天15/20km/h及雨天20km/h碰撞：完整36次为33成功、3碰撞，全部保留为development_v1。单帧中心规则等待过晚，随后近距框截断与漏检又使几何输出失真；盲诊断保留危险判断/感知候选，不宣称唯一根因。', '',
        '最终predictive控制保留车辆footprint与0.75秒保持，只为行人增加检测框历史：用自身速度补偿图像方位变化，稳健估计横向运动，提前两秒判断进入原行人走廊。输入没有actor几何或mask。原晴15轨迹离线回放约7.95秒形成预警；闭环定向复测与最终完整矩阵另外验证，离线回放本身不算修好。静止路边行人加尺度抖动、远离行人、提前横穿的离线回归测试分别保留。', '',
        '四组晴雨15/20km/h定向普通模型复测见pedestrian_repair；S04同帧可见框下footprint/predictive的模块对照见pedestrian_oracle。最终development与confirmation使用同一predictive策略，修复后重新跑齐，而非以原先30次成绩替代。', '',
        '## 独立驾驶确认', '']
    for label in ['development', 'confirmation']:
        if label not in data:
            continue
        rows = data[label]
        for suffix, selected in [('五类主矩阵', [r for r in rows if r['case'].get('scenario-id', 'S01') != 'S04']),
                                 ('S04晚触发行人', [r for r in rows if r['case'].get('scenario-id') == 'S04'])]:
            lines.append(f'- {label} {suffix}：{sum(r["task_success"] for r in selected)}/{len(selected)}任务成功，{sum(r["collision"] for r in selected)}次碰撞。')
    lines += ['', '独立驾驶确认使用冻结后方案与Town03直路；Town01用于开发。Town03最初默认出生点与场景碰撞，0次有效驾驶，异常全部留档。随后关闭模型和控制评测，依据地图顺序、出生点和目标运动选择首条物理可行路线；策略和权重未变。天气为ClearNoon/HardRainNoon，速度为10/15/20km/h，五类为行人、静止车辆、前车刹车、切入车辆、横向车辆。不同地图/道路提供独立条件，改seed本身不被当作独立性证据。确认失败不得删去；若据此修改方案，必须另留新确认条件。', '',
        '## 自动故障定位验证', '',
        '诊断只读取summary、逐帧控制/检测日志和独立观测器visibility_truth.json，不读取config中的注入答案。独立评分器才读取设计中的答案。四种注入分别作用于检测输出、估计几何输出、危险输出和制动执行接口。两个速度、不同起始时间、晴雨重复，另有无注入控制。', '',
        '|输入来源|故障准确数/总数|单模块覆盖|误报/无注入|无法确定或无支持|', '|---|---|---|---|---|']
    for report in reports.values():
        for source, metrics in report['diagnosis_metrics'].items():
            faults, controls = metrics['fault_counts'], metrics['control_counts']
            lines.append(f'|{source}|{faults["exact_correct"]}/{faults["trials"]}|{faults["single_supported"]}/{faults["trials"]}|{controls["false_positive"]}/{controls["trials"]}|{faults["uncertain_or_no_support"]}|')
    lines += ['', 'oracle_diagnostic用同帧可见掩码框隔离自然感知误差，只用于验证定位接口；ordinary_model使用真实YOLO输出。准确率分母是这些预定注入试验，不能推出任意自然事故都可唯一定位。无注入不等于没有自然模型输出误差，普通模型组的误报率是相对注入标签计算；成功运行中的风险相关漏检仍保留为模块异常证据。依赖仿真真值的事后观测器不是已部署的纯车载在线诊断。', '',
        '## 离线检测结果', '', '|确认数据|mAP50|mAP50–95|', '|---|---:|---:|']
    for r in training['test_results']:
        lines.append(f'|{r["test_set"]}|{r["mAP50"]:.5f}|{r["mAP50_95"]:.5f}|')
    old_record=json.loads((a.root/'training_runs/mixed_weather_20261105/experiment.json').read_text())
    old={r['test_weather']:r for r in old_record['test_results']}
    new={r['test_set']:r for r in training['test_results']}
    lines += ['', '|历史测试天气|旧混合mAP50–95|新课程mAP50–95|变化（百分点）|', '|---|---:|---:|---:|']
    for w in ['clear','rain']:
        lines.append(f'|{w}|{old[w]["mAP50_95"]*100:.2f}%|{new[w]["mAP50_95"]*100:.2f}%|{(new[w]["mAP50_95"]-old[w]["mAP50_95"])*100:+.2f}|')
    lines += ['', '新模型历史总体检测AP下降，不能宣称全面感知提升。侧向近距开发探针的改善与通用检测指标是不同证据；驾驶安全变化需结合2×2消融与独立任务结果解释。Town03图像确认集没有同批旧模型基线，不能仅凭其AP声称优于旧模型。', '',
        '历史晴雨测试与Town03确认图均未用于本轮选模；历史晴雨测试此前已多次评价，不是全新未知测试集。针对历史碰撞采样帧的检查属于开发探针，不能替代独立驾驶结果，也不能把小样本匹配率叫mAP。新增800张保留RGB、标签和实例元数据，但采集时未保存原始掩码；新驾驶证据保留了逐采样掩码。', '',
        '## 保留的失败与边界', '']
    for label, rows in data.items():
        failed = [r for r in rows if not r['task_success']]
        lines.append(f'- {label}：{len(failed)}个非成功任务；完整条目见对应results.csv/JSON和Release视频。')
    lines += ['', '结论限于上述脚本化CARLA交互、两种天气、三个目标速度与所用道路。不是自然城市交通、端到端驾驶、强化学习或真实道路安全证明。组员分工仍由组内确认，不代填贡献；AI辅助应按课程要求声明。', '',
        '第一版开发复用CARLA服务时发生过stream-session原生断言，受影响试验记录为运行异常。此后每次试验重启自建服务。未封口的异常MP4按原字节保留并标记不可播放；其余有效视频的压缩前后帧数、尺寸和帧率均核对。', '',
        '原始失败基线提交1d42b0c及next-stage-20261105 Release保留。修复数据、权重和完整试验以新Release交付，哈希与压缩衍生关系可核查。']
    if (a.output.parent/'s04_braking_evidence.png').exists():
        shutil.copy2(a.output.parent/'s04_braking_evidence.png',a.output/'s04_braking_evidence.png')
        lines+=['','![同一场景的修复前后制动时序](s04_braking_evidence.png)']
    (a.output / '修复验证报告.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout='constrained')
    if 'ablation' in data:
        groups = defaultdict(list)
        for r in data['ablation']:
            c = r['case']; model = '旧混合' if 'mixed_weather' in c['weights'] else '新通用'
            groups[model + '\n' + c['controller']].append(r)
        labels = [k for k in ['旧混合\nreference','旧混合\nfootprint','新通用\nreference','新通用\nfootprint'] if k in groups]
        values = [sum(r['collision'] for r in groups[k]) for k in labels]
        axes[0].bar(labels, values, color=['#c44e52', '#dd8452', '#4c72b0', '#55a868'])
        for i,value in enumerate(values):axes[0].text(i,value+.08,str(value),ha='center')
        axes[0].set_title('横向车辆2×2消融：碰撞次数')
        axes[0].set_ylabel('碰撞试验 / 每组4次')
        axes[0].set_ylim(0, 4.5)
    selected = [(label, data[label]) for label in ['development', 'confirmation'] if label in data]
    axes[1].bar([k for k,_ in selected], [sum(r['task_success'] for r in rows) for _,rows in selected], color=['#4c72b0', '#55a868'])
    axes[1].set_title('完整任务成功：30主矩阵 + 6晚触发行人')
    axes[1].set_ylabel('任务成功数 / 36次')
    axes[1].set_ylim(0, 40)
    fig.savefig(a.output / 'driving_repair_overview.png', dpi=180)
    plt.close(fig)
    probe=a.root/'outputs/repair_collision_frames_20261105'
    if (probe/'comparison.json').exists():
        shutil.copy2(probe/'comparison.json',a.output/'development_collision_frame_probe.json')
        fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
        for row,index in enumerate([2,6]):
            for col,name in enumerate(['old_mixed','curriculum']):
                axes[row,col].imshow(plt.imread(probe/f'{index:02d}_{name}.png'))
                axes[row,col].axis('off')
                axes[row,col].set_title(('晴天' if row==0 else '雨天')+' | '+('旧混合' if col==0 else '新课程'))
        fig.suptitle('开发碰撞帧的固定模型对照：白框为可见真值；不代表独立性能估计')
        fig.savefig(a.output/'collision_frame_probe.png',dpi=180);plt.close(fig)
    (a.output / 'campaign_audit.json').write_text(json.dumps(reports, indent=2), encoding='utf-8')
    print('Report generated from', len(reports), 'audited complete batches')


if __name__ == '__main__':
    main()
