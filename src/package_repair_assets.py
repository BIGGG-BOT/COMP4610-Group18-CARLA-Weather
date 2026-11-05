"""Package reproducible data and fixed checkpoints; never initial third-party weights."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    assert not a.output.exists()
    run = a.root / 'training_runs/curriculum_repair_20261105'
    record = json.loads((run / 'experiment.json').read_text())
    assert record['status'] == 'complete' and sha(record['best']) == record['best_sha256']
    files = []
    for folder in ['weather_paired_v3_20261016', 'vehicle_curriculum_20261105']:
        dataset = a.root / 'datasets' / folder
        for path in sorted(dataset.rglob('*')):
            if path.is_file() and path.suffix.lower() in ('.jpg', '.png', '.txt', '.json', '.md', '.py'):
                files.append((path, 'assets/' + folder + '/' + path.relative_to(dataset).as_posix()))
    files += [(Path(record['best']), 'src/models/curriculum_best.pt'),
        (a.root / 'training_runs/mixed_weather_20261105/mixed/weights/best.pt', 'src/models/mixed_best.pt')]
    # Include both historical specialists for the original three comparators.
    historical = json.loads((a.root / 'training_runs/weather_50epochs_20261016/experiment.json').read_text())
    for weather in ['clear', 'rain']:
        files.append((Path(historical['runs'][weather]['best']), 'src/models/' + weather + '_best.pt'))
    checks = {}
    with zipfile.ZipFile(a.output, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for path, name in files:
            assert path.exists(), path
            z.write(path, name, compress_type=zipfile.ZIP_STORED if path.suffix in ('.jpg','.png') else zipfile.ZIP_DEFLATED)
            checks[name] = sha(path)
        z.writestr('repair_asset_checksums.json', json.dumps(checks, indent=2))
    with zipfile.ZipFile(a.output) as z:
        assert z.testzip() is None
    result = {'file': a.output.name, 'sha256': sha(a.output), 'bytes': a.output.stat().st_size,
        'files': len(files), 'original_upstream': 'Pinned download with prepare_assets.py; not redistributed.',
        'images': 2000, 'final_checkpoint': record['best_sha256']}
    a.output.with_suffix('.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
