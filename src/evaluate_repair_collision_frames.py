"""Fixed-checkpoint comparison on previously captured development collisions.

This is a targeted development probe, never a held-out safety or AP estimate.
Uses visible-mask labels and the same 0.35 confidence as the driving runner.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import cv2
from ultralytics import YOLO
from verify_visible_misses import iou


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--old', type=Path, required=True)
    p.add_argument('--new', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    runs = [x.parent for x in a.capture.glob('**/capture_manifest.json')]
    samples = []
    for run in runs:
        manifest = json.loads((run / 'capture_manifest.json').read_text())
        summary = json.loads((run / 'summary.json').read_text())
        for s in manifest['samples']:
            if s['sim_s'] >= summary['sim_duration_s'] - 2:
                samples.append((run, s))
    report = {'images': len(samples), 'models': {}, 'per_image': [],
        'scope': 'Biased development collision frames, fixed checkpoints, no selection or training. Box matching at IoU .5 and confidence .35, not mAP or driving safety.'}
    for name, weights in [('old_mixed', a.old), ('curriculum', a.new)]:
        model = YOLO(str(weights))
        counts = Counter()
        for i, (run, sample) in enumerate(samples):
            image = run / 'ground_truth_samples/images' / (sample['stem'] + '.jpg')
            assert hashlib.sha256(image.read_bytes()).hexdigest() == sample['image_sha256']
            result = model.predict(str(image), device=0, imgsz=640, conf=.35, verbose=False)[0]
            preds = [{'class_id': int(c), 'box': b} for c,b in zip(result.boxes.cls.cpu().tolist(), result.boxes.xyxy.cpu().tolist())]
            used = set()
            image_counts = Counter()
            for gt in sample['labels']:
                if gt['visible_pixels'] < 100:
                    continue
                candidates = [(iou(gt['box'], pred['box']), j) for j,pred in enumerate(preds) if pred['class_id'] == gt['class_id'] and j not in used]
                score, idx = max(candidates, default=(0, None))
                key = 'vehicle' if gt['class_id'] == 0 else 'pedestrian'
                image_counts[key + '_truth'] += 1
                if score >= .5:
                    used.add(idx)
                    image_counts[key + '_matched'] += 1
            counts.update(image_counts)
            report['per_image'].append({'model': name, 'weather': sample['weather'], 'sim_s': sample['sim_s'],
                'image_sha256': sample['image_sha256'], **dict(image_counts)})
            annotated = result.plot()
            for gt in sample['labels']:
                if gt['visible_pixels'] >= 100:
                    x1,y1,x2,y2 = map(int, gt['box'])
                    cv2.rectangle(annotated, (x1,y1), (x2,y2), (255,255,255), 1)
            cv2.putText(annotated, name + ' | white = visible truth', (8,25), cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2)
            cv2.imwrite(str(a.output / f'{i:02d}_{name}.png'), annotated)
        report['models'][name] = {'sha256': hashlib.sha256(weights.read_bytes()).hexdigest(), **dict(counts)}
    (a.output / 'comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k != 'per_image'}, indent=2))


if __name__ == '__main__':
    main()
