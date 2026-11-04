"""Evidence rules, not causal proof. Uses only logs, never injection answers.
Runs offline without CARLA, CUDA, YOLO or private assets.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import time
import hashlib


def number(row,key,default=0.):
    try:return float(row.get(key,default))
    except (TypeError,ValueError):return default

def truth(v):return str(v).lower() in ('true','1')

def analyze(rows, detections, collisions):
    findings=[]
    boxes=defaultdict(list)
    for d in detections: boxes[str(d['frame'])].append(d)
    if not rows:return {'result':'undetermined','suspected_modules':[],'findings':[], 'reason':'No driving log'}
    collision_frames=[int(c['frame']) for c in collisions]
    last_collision=min(collision_frames) if collision_frames else None
    selected=[r for r in rows if last_collision is None or last_collision-60 <= int(r['frame']) <= last_collision]
    previous=None
    previous_boxes=[]
    for r in selected:
        t=number(r,'sim_s'); speed=number(r,'speed_kmh')/3.6
        hazard=truth(r.get('hazard')); raw=truth(r.get('raw_hazard',r.get('hazard')))
        brake=number(r,'brake'); requested=number(r,'requested_brake',brake)
        evidence={'frame':int(r['frame']),'sim_s':t,'speed_m_s':speed,'brake':brake}
        def add(module,rule,reason):
            # Keep the first event for each rule to avoid counting frames as cases.
            if not any(f['rule']==rule for f in findings):
                findings.append({'module':module,'rule':rule,'reason':reason,**evidence})
        if requested>=.5 and brake<.1:
            add('control_execution','command_not_applied','Requested braking differs from applied command; inspect control interface.')
        if raw and not hazard:
            add('hazard_decision','hazard_suppressed','A box satisfies the risk filter but final hazard state is false.')
        if hazard and brake<.1 and str(r.get('state'))!='GOAL':
            add('control_execution','hazard_without_brake','Hazard true without brake command.')
        if previous and truth(previous.get('hazard')) and not hazard and speed>0.2:
            add('hazard_decision','early_release_candidate','Brake/hazard released while moving; verify target clearance from video.')
        current_boxes=boxes[str(r['frame'])]
        for d in current_boxes:
            distance=number(d,'estimated_distance_m',1e6)
            lateral=number(d,'estimated_lateral_m',1e6)
            if 0<distance<20 and 1.9<=abs(lateral)<2.5 and not hazard:
                add('geometry_or_hazard_policy','lateral_boundary_candidate','Nearby detection lies just outside reference corridor; geometry and policy are not separable from this evidence.')
            matches=[b for b in previous_boxes if b.get('class_name')==d.get('class_name')]
            if matches and 0 < distance < 25:
                jump=min(abs(lateral-number(b,'estimated_lateral_m',lateral)) for b in matches)
                if jump>4:
                    add('geometry_estimation','geometry_jump_candidate','All same-class previous boxes differ laterally by >4 m in one frame; correspondence remains uncertain.')
        relevant_now=sum(b.get('class_name') in ('vehicle','pedestrian') for b in current_boxes)
        relevant_before=sum(b.get('class_name') in ('vehicle','pedestrian') for b in previous_boxes)
        if previous and relevant_before>0 and relevant_now==0 and speed>0.2:
            add('perception','detection_gap_candidate','Vehicle/pedestrian detections disappeared; visibility/occlusion must be checked before calling this a miss.')
        previous=r
        previous_boxes=current_boxes
    modules=sorted({f['module'] for f in findings})
    strong=[f['module'] for f in findings if f['rule'] in ('command_not_applied','hazard_suppressed')]
    # Direct interface contradictions outrank weak temporal cues, without consulting injection labels.
    # Without an observed collision, weak cues alone are informational warnings,
    # not accusations that a module caused a driving failure.
    primary=sorted(set(strong)) if strong else (modules if collisions else [])
    return {'analysis_version':'triage_rules_v2', 'result':'single_suspect' if len(primary)==1 else ('multiple_suspects' if primary else ('undetermined' if collisions else 'no_collision_or_direct_fault')),
        'suspected_modules':primary,'all_candidate_modules':modules,'findings':findings,'collision_observed':bool(collisions),
        'scope':'Rule-based triage only; candidates are not confirmed root causes. No visibility ground truth or intervention proof.',
        'next_step':'Replay the same config; replace or repair one candidate module at a time. Preserve unresolved cases.'}


def load_csv(p):
    if not p.exists():return []
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path)
    a=p.parse_args();t=time.perf_counter()
    # Deliberately do not load config.json: injection labels cannot leak into rules.
    report=analyze(load_csv(a.run/'driving_log.csv'),load_csv(a.run/'detections.csv'),
        json.loads((a.run/'collisions.json').read_text()) if (a.run/'collisions.json').exists() else [])
    report['analysis_wall_s']=time.perf_counter()-t
    report['analyzer_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out=a.output or a.run;out.mkdir(parents=True,exist_ok=True)
    (out/'diagnosis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    module_names={'perception':'感知与检测','geometry_estimation':'几何位置估计','geometry_or_hazard_policy':'几何估计或危险边界（尚不能区分）','hazard_decision':'危险判断','control_execution':'控制执行'}
    reasons={'command_not_applied':'请求的刹车与实际下发命令不一致，需检查控制接口。',
        'hazard_suppressed':'检测框已满足危险筛选，但最终危险标记却为否。',
        'hazard_without_brake':'危险标记为真，但没有刹车命令。',
        'early_release_candidate':'行驶中危险状态解除；需用视频核对目标是否确已离开。',
        'lateral_boundary_candidate':'近处目标落在参考走廊边缘之外，尚不能区分几何误差与危险策略。',
        'geometry_jump_candidate':'相邻帧同类目标的横向估计跳变；目标对应关系仍需核对。',
        'detection_gap_candidate':'车辆/行人框暂时消失，需检查可见性与遮挡，不能直接认定漏检。'}
    result_names={'single_suspect':'一个可疑模块','multiple_suspects':'多个可疑模块，尚不能唯一定位',
        'undetermined':'证据不足，无法确定','no_collision_or_direct_fault':'未观察到碰撞或直接接口矛盾'}
    text=['# 自动故障线索报告','',f"结果：{result_names.get(report['result'],report['result'])}",
        f"可疑模块：{', '.join(module_names.get(m,m) for m in report['suspected_modules']) or '本次未作模块故障指认'}",'',
        '这是规则筛查，不是自动确认根因。检测消失可能是遮挡；边界问题可能同时涉及几何与危险策略。','',
        '| 模块 | 时间/帧 | 证据 |','|---|---|---|']
    for f in report['findings']:text.append(f"| {module_names.get(f['module'],f['module'])} | {f['sim_s']:.2f}s / {f['frame']} | {reasons.get(f['rule'],f['reason'])} |")
    text+=['','下一步：固定相同配置，每次只替换一个模块复测；证据不充分保留无法确定。']
    (out/'diagnosis.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':main()
