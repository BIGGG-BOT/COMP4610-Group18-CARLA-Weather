"""Keep car-to-car natural collision data separate from pedestrians/injections.

Post-freeze analysis data, not retroactive training. Whole runs remain groups.
Visible labels are from synchronized instance masks, not detector predictions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    records = []; groups = []
    for batch in a.batch:
        for row in json.loads((batch / 'results.json').read_text()):
            case = row['case']
            if not row['collision'] or case.get('fault', 'none') != 'none' or case.get('oracle'):
                continue
            run = Path(row['run_directory'])
            collision = json.loads((run / 'collisions.json').read_text())
            if not any(c['other'].startswith('vehicle.') for c in collision):
                continue
            summary = json.loads((run / 'summary.json').read_text())
            manifest = json.loads((run / 'capture_manifest.json').read_text())
            group = batch.name + '__' + row['case_id']
            groups.append({'group': group, 'source_run': str(run), 'case': case,
                           'collisions': collision, 'status': summary['status']})
            for sample in manifest['samples']:
                if sample['sim_s'] < summary['sim_duration_s'] - 2:
                    continue
                assert sample['frame'] == sample['mask_frame']
                saved = {}
                for kind, ext in [('images', '.jpg'), ('labels', '.txt'), ('masks', '.png')]:
                    source = run / 'ground_truth_samples' / kind / (sample['stem'] + ext)
                    dest = a.output / kind / group / source.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, dest)
                    saved[kind] = dest.relative_to(a.output).as_posix()
                    saved[kind + '_sha256'] = hashlib.sha256(dest.read_bytes()).hexdigest()
                assert saved['images_sha256'] == sample['image_sha256']
                assert saved['labels_sha256'] == sample['label_sha256']
                records.append({'group': group, 'sim_s': sample['sim_s'], 'frame': sample['frame'],
                    'weather': case['weather'], 'speed_kmh': case['speed'], 'labels': sample['labels'], **saved})
    result = {'interaction': 'vehicle-to-vehicle collision', 'groups': groups, 'samples': records,
        'split': 'UNASSIGNED: preserve complete runs as groups; do not randomly split neighboring frames.',
        'usage': 'Post-freeze natural-failure evidence. Never used to train or choose curriculum_best.pt. Not an independent model benchmark.'}
    (a.output / 'manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('Separate natural car-to-car collision dataset:', len(groups), 'runs;', len(records), 'RGB/mask/label samples')


if __name__ == '__main__':
    main()
