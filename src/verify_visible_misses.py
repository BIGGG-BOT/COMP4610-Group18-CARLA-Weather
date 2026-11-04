"""Post-run visibility check using independent mask labels; never control input.
Render instance IDs are NOT assumed to equal CARLA actor IDs.
"""
import argparse,csv,hashlib,json
from collections import defaultdict
from pathlib import Path

def iou(a,b):
    area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area
    return area/union if union>0 else 0.

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    data=json.loads((a.run/'capture_manifest.json').read_text());summary=json.loads((a.run/'summary.json').read_text())
    detections=defaultdict(list)
    with (a.run/'detections.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['class_name'] in ('vehicle','pedestrian'):
                detections[int(r['frame'])].append({'class_id':0 if r['class_name']=='vehicle' else 1,
                    'box':[float(r[k]) for k in ['x1','y1','x2','y2']]})
    cases=[];end=summary['sim_duration_s']
    for sample in data['samples']:
        if sample['frame']!=sample['mask_frame']:raise RuntimeError('Unsynchronized mask label')
        stem=sample['stem'];folder=a.run/'ground_truth_samples'
        for kind,ext,key in [('images','.jpg','image_sha256'),('labels','.txt','label_sha256')]:
            if hashlib.sha256((folder/kind/(stem+ext)).read_bytes()).hexdigest()!=sample[key]:raise RuntimeError('Sample hash mismatch')
        if sample['sim_s']<end-2:continue
        used=set()
        for obj in sample['labels']:
            gt=obj['box']
            if obj['visible_pixels']<100 or gt[2]-gt[0]<10 or gt[3]-gt[1]<10:continue
            pred=detections[sample['frame']];options=[(iou(gt,d['box']),i) for i,d in enumerate(pred) if d['class_id']==obj['class_id'] and i not in used]
            best,index=max(options,default=(0.,None))
            status='no_same_class_prediction' if not options else ('matched' if best>=.5 else 'poor_box_overlap')
            if status=='matched':used.add(index)
            cases.append({'frame':sample['frame'],'sim_s':sample['sim_s'],'class_id':obj['class_id'],
                'box':gt,'visible_pixels':obj['visible_pixels'],'best_iou':best,'status':status})
    result={'run_status':summary['status'],'window':'last 2 simulation seconds, sampled every 0.5s',
        'min_visible_pixels':100,'min_box_width_height':10,'matching_iou':.5,'instances':len(cases),
        'no_same_class_prediction':sum(c['status']=='no_same_class_prediction' for c in cases),
        'poor_box_overlap':sum(c['status']=='poor_box_overlap' for c in cases),'matched':sum(c['status']=='matched' for c in cases),
        'cases':cases,'scope':'Independent visible-mask labels confirm perception-output errors in sampled frames, not a globally unique collision cause. Instance rendering IDs are not actor IDs.'}
    (a.run/'visible_miss_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))

if __name__=='__main__':main()
