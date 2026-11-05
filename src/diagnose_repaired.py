"""Post-run diagnosis from synchronized evaluation observers and interface logs.
Never reads fault injection labels. Truth observers are not controller inputs.
"""
import argparse,csv,json,math
from collections import defaultdict
from pathlib import Path
from verify_visible_misses import iou

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    summary=json.loads((a.run/'summary.json').read_text());truth=json.loads((a.run/'visibility_truth.json').read_text())
    with (a.run/'driving_log.csv').open(encoding='utf-8-sig') as f:rows={int(r['frame']):r for r in csv.DictReader(f)}
    boxes=defaultdict(list)
    if (a.run/'detections.csv').exists():
        with (a.run/'detections.csv').open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):boxes[int(r['frame'])].append(r)
    evidence=defaultdict(list)
    target_class=1 if summary['scenario']=='pedestrian' else 0
    for t in truth:
        r=rows[t['frame']];time=float(r['sim_s']);depth=t['target_depth_m'];lat=t['target_lateral_m']
        def add(module,reason):
            if len(evidence[module])<4:evidence[module].append({'frame':t['frame'],'sim_s':time,'reason':reason})
        if float(r['requested_brake'])>=.5 and float(r['brake'])<.1:add('control_execution','Requested braking is not applied')
        if r['raw_hazard']=='True' and r['hazard']=='False':add('hazard_decision','Risk filter is true but final hazard is cleared')
        if depth is None or depth<=0 or depth>30:continue
        u=min(799,max(0,400+400*lat/depth))
        candidates=[g for g in t['visible_boxes'] if g['class_id']==target_class and g['visible_pixels']>=100]
        if not candidates:continue
        gt=min(candidates,key=lambda g:abs((g['box'][0]+g['box'][2])/2-u))
        if abs((gt['box'][0]+gt['box'][2])/2-u)>max(80,(gt['box'][2]-gt['box'][0])/2):continue
        name='pedestrian' if target_class else 'vehicle'
        detections=[d for d in boxes[t['frame']] if d['class_name']==name]
        overlap=[(iou(gt['box'],[float(d[k]) for k in ['x1','y1','x2','y2']]),d) for d in detections]
        match=max(overlap,key=lambda x:x[0],default=(0,None))
        risk=t['predicted_overlap_2s_eval_only']
        if match[0]<.5:
            if risk or (summary['collision_events'] and time>=summary['sim_duration_s']-2):add('perception','Visible target lacks a matching predicted box')
            continue
        d=match[1];estimated_lat=float(d['estimated_lateral_m'])
        if abs(estimated_lat-lat)>3:
            add('geometry_estimation','Matched target lateral estimate differs from independent camera geometry by >3m')
            continue
        if summary['collision_events'] and risk and r['hazard']=='False' and float(r['speed_kmh'])>1:
            add('hazard_decision','Perception matches visible target, geometry has no large lateral error, predicted footprints overlap, but no hazard')
    if evidence.get('control_execution'):modules=['control_execution']
    elif any('Risk filter is true' in e['reason'] for e in evidence.get('hazard_decision',[])):modules=['hazard_decision']
    elif evidence.get('geometry_estimation'):modules=['geometry_estimation']
    elif evidence.get('perception'):modules=['perception']
    else:modules=sorted(evidence)
    result={'suspected_modules':modules,'result':'single_supported_module' if len(modules)==1 else ('multiple_or_uncertain' if modules else 'no_supported_fault'),
        'evidence':dict(evidence),'scope':'Simulator-assisted post-run observer diagnosis. No injection answers read; no globally unique causal claim. Natural coupled cases require substitution reruns.'}
    (a.run/'diagnosis_v3.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))

if __name__=='__main__':main()
