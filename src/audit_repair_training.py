"""Independent data/checkpoint audit. Does not train or choose a checkpoint."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    run = a.root / 'training_runs/curriculum_repair_20261105'
    record = json.loads((run / 'experiment.json').read_text())
    assert record['status'] == 'complete'
    rows = list(csv.DictReader((run / 'curriculum/results.csv').open()))
    assert len(rows) == 50 and all(math.isfinite(float(v)) for r in rows for v in r.values())
    assert sha(a.root / 'models/yolo_carla_best.pt') == record['weights_source_sha256']
    assert sha(record['best']) == record['best_sha256']
    manifest = json.loads((a.root / 'datasets/vehicle_curriculum_20261105/manifest.json').read_text())
    groups = {}; counts = Counter(); labels = Counter()
    for item in manifest:
        previous = groups.setdefault(item['group'], item['split'])
        assert previous == item['split']
        assert sha(item['image']) == item['image_sha256'] and sha(item['label']) == item['label_sha256']
        counts[item['split']] += 1
        for label in item['labels']:
            labels[(item['split'], label['class_id'])] += 1
    lists = {s: [Path(x) for x in (run / (s + '.txt')).read_text().splitlines() if x] for s in ['train', 'val', 'test']}
    hashes = {s: {sha(x) for x in paths} for s, paths in lists.items()}
    historical_tests = [x for w in ['clear', 'rain'] for x in (a.root / 'datasets/weather_paired_v3_20261016' / w / 'images/test').glob('*.jpg')]
    hashes['historical_test'] = {sha(x) for x in historical_tests}
    overlaps = {f'{x}/{y}': len(hashes[x] & hashes[y]) for x in hashes for y in hashes if x < y}
    assert not any(overlaps.values()), overlaps
    result = {'status': 'passed', 'epochs_completed': len(rows), 'all_csv_values_finite': True,
        'initial_weights_unchanged': True, 'best_checkpoint_sha256': record['best_sha256'],
        'new_images': dict(counts), 'total_train_val_confirmation': {s: len(v) for s,v in lists.items()},
        'new_groups': dict(Counter(groups.values())), 'cross_partition_exact_image_hash_overlap': overlaps,
        'label_instances': {f'{s}/{c}': n for (s,c), n in labels.items()},
        'selection': record['selection'], 'test_results': record['test_results'],
        'limitations': 'Whole collection groups isolated; same-town correlated imagery remains. Exact-hash audit does not prove all scenes visually independent.'}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
