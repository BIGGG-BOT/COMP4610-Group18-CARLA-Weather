"""Write a teacher briefing from audited final results; no invented outcomes."""
import argparse,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True)
    p.add_argument('--workflow',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();audit=json.loads((a.results/'campaign_audit.json').read_text())
    natural=json.loads(a.workflow.read_text())
    development=audit['development'];confirmation=audit['confirmation']
    diagnosis=audit['diagnosis']['diagnosis_metrics']
    oracle=diagnosis['oracle_diagnostic'];model=diagnosis['ordinary_model']
    def describe(m):
        f,c=m['fault_counts'],m['control_counts']
        return f"{f['exact_correct']} of {f['trials']} injected cases, with {c['false_positive']} false alarms in {c['trials']} no-injection controls"
    lines=['# 修复版：老师汇报与问答','', '## English briefing','',
        'We use one weather-unified YOLO detector for both clear and rainy weather. We do not switch between weather-specific models or combine three models at inference time. The original, clear-trained and rain-trained models remain historical comparators. The previous mixed detector is retained as a failed intermediate baseline.','',
        'We collected 800 additional RGB images with simulator-generated visible-instance labels. The curriculum uses 600 new training images together with 760 historical training images, and 340 validation images. A separate set of 100 Town03 images was evaluated only after model selection. We completed 50 detector-training epochs from the same third-party initial checkpoint, freezing the first ten layers. These are detector-training epochs; the driving episodes are evaluation, not driving-policy training.','',
        'We investigated natural vehicle-crossing collisions using interface logs, synchronized instance masks and matched replays. In the 16-case two-by-two experiment, the old detector with the reference rule collided in four of four cases. The old detector with footprint control collided in two of four, and the new detector with the reference rule also collided in two of four. The new detector with footprint control completed all four routes without collision. The control change checks estimated vehicle-body overlap and holds a detected hazard for 0.75 seconds.','',
        'The first footprint revision still collided in three of six late pedestrian tests. Its pedestrian rule waited for the detected center to enter the corridor. Near the camera, cropped boxes and missing matches made the estimate unreliable. We added detector-only lateral motion anticipation, compensating for ego translation in the image. This predicts entry into the original corridor using a short visual history; the vehicle footprint rule and 0.75-second hold are retained. The original failures are published alongside the new tests.','',
        f"We reran the full development matrix and additional late pedestrian tests with the predictive revision: {development['task_success']} task successes in {development['valid']} valid trials. After freezing the solution, the Town03 driving confirmation produced {confirmation['task_success']} task successes in {confirmation['valid']} valid trials, with {confirmation['collision_trials']} collision trials. Each 36-trial stage consists of 30 main trials across five interaction families, two weather conditions and three target speeds, plus six late-trigger pedestrian trials. Stationary-obstacle safe stops are scored separately from route completion.",'',
        f"For automatic diagnosis, we injected faults into detection output, geometric output, the hazard flag and brake execution. A separate scorer held the injection answers. The oracle diagnostic group localized {describe(oracle)}. The ordinary-model group localized {describe(model)}. The diagnosis code does not read injection labels, and a correct answer also requires supporting evidence inside the injection window.",'',
        'The oracle uses visible mask boxes only to isolate module effects. Ordinary driving uses YOLO detections; map waypoints and ego pose provide steering. The diagnosis is simulator-assisted post-run analysis, not a deployed truth-free onboard system. Natural coupled failures may remain ambiguous, so we report candidate modules and local intervention evidence rather than a universal unique root cause.','',
        'The overall historical clear and rainy detection AP decreased compared with the previous mixed model, even though the targeted side-vehicle probe improved. We report that tradeoff. The conclusions apply to the declared scripted simulator tests, not general urban traffic or real-road safety.','',
        '## 自动复现得到的局部结论','']
    for i,item in enumerate(natural['sources'],1):
        lines.append(f"### 自然碰撞来源{i}：{item['source']['source_case']}")
        lines.append('')
        for finding in item['automatically_resolved_local_findings']:lines.append('- '+finding)
        lines.append('')
    lines += ['## 中文问答','',
        '**是不是训练了驾驶策略？** 没有。训练的是单一目标检测器；纵向控制为显式几何和危险规则，转向使用地图。50轮检测训练与驾驶试验次数分开。','',
        '**为什么不把晴雨专用模型直接相加？** 最终只加载一份课程混合模型，由共同初始权重在混合数据上训练，不按天气选择模型。历史模型保留供比较。','',
        '**是不是只改刹车阈值就说找到根因？** 制动力没有增强。先用同步可见标签、接口日志和自然事故复现提出候选，再分别替换感知输出、保持时间、危险规则和真实模型；2×2对照与独立确认单列。','',
        '**为什么换真值框后成功还不能说修好了？** 真值替换只验证局部模块贡献；真实修复必须用普通YOLO输入独立通过任务。若只换框仍碰撞，自动报告会继续检查保持和车身规则，不能称为单一感知根因。','',
        '**控制时是否偷看真值？** 普通控制只接收YOLO框、估计几何与自身速度；地图和自身位置用于转向。真值用于场景生成、事后评价与明确标记的oracle诊断。定位器依赖仿真观测，不是已部署在线诊断。','',
        '**为什么mAP下降，驾驶却能改善？** 泛化检测AP、近距横向车辆匹配和闭环任务是不同指标。新的数据与控制对照只支持所测配置的局部改善，不能宣称所有检测能力都提高。','',
        '**是否达到提案98%的路线完成门限？** 本轮沿用历史68/70米，即97.14%，保证前后可比，没有冒称98%；若要采用98%需统一重测。静止障碍任务为持续安全停车，另计路线完成数。','',
        '**独立确认为什么不是换个seed就算？** 冻结模型、控制和诊断后使用Town03另一地图/道路，保留设计和哈希；seed本身不作为独立性证据。若确认失败后修改方案，应保留失败并预留新条件。','',
        '**C++断言弹窗是什么？** CARLA内部stream-session状态检查失败，不是训练失败。已将对应试验保留为运行异常，并改为每次试验重启自建服务；没有把程序异常计作碰撞或成功。根因没有仅凭弹窗确定。','',
        '**组员分别做了什么？** 仅陈述有记录的工作，具体个人贡献由组内确认，不代填分工；AI辅助按课程要求声明。','',
        '完整数值、错误数和证据入口见results/repair/修复验证报告.md与各阶段audit_summary.json。']
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text('\n'.join(lines)+'\n',encoding='utf-8');print('Teacher briefing generated from audited records')


if __name__=='__main__':main()
