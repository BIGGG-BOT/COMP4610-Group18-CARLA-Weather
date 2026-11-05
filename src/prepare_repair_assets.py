"""Verify extracted Release hashes and rebuild portable dataset paths.

Run before training on a different machine. Original manifests are retained;
train_curriculum_model resolves image paths by dataset-root/split/stem.
"""
import argparse
import hashlib
import json
from pathlib import Path
import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path.cwd())
    a = p.parse_args()
    root = a.root.resolve()
    checks = json.loads((root / 'repair_asset_checksums.json').read_text())
    for relative, expected in checks.items():
        assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == expected, relative
    for w in ['clear', 'rain']:
        dataset = root / 'assets/weather_paired_v3_20261016'
        spec = {'path': (dataset / w).as_posix(), 'train': 'images/train', 'val': 'images/val',
                'test': 'images/test', 'names': {0: 'vehicle', 1: 'pedestrian'}}
        (dataset / (w + '.yaml')).write_text(yaml.safe_dump(spec), encoding='utf-8')
    print('Verified', len(checks), 'Release files; rebuilt local data YAMLs.')


if __name__ == '__main__':
    main()
