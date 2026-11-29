"""Inventory locally available historical route evidence, without claiming independence.

Read-only inputs; output belongs outside the evidence directories. No CARLA dependency.
"""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def inventory(root):
    groups, incomplete, scanned = {}, [], 0
    for directory in ('results', 'repair_runs'):
        for path in sorted((root / directory).rglob('config.json')):
            scanned += 1
            relative = path.relative_to(root).as_posix()
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            route, start, town = data.get('route'), data.get('start'), data.get('map')
            if not route or not start or not town:
                incomplete.append(relative)
                continue
            points = []
            for point in route:
                pose = {k: float(point[k]) for k in ('x', 'y', 'z', 'yaw')}
                if not all(math.isfinite(v) for v in pose.values()):
                    raise ValueError('Nonfinite route pose: ' + relative)
                points.append(pose)
            town = town.rsplit('/', 1)[-1]
            geometry = {'map': town, 'start': start, 'route': points}
            key = hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest()
            if key not in groups:
                groups[key] = dict(geometry, route_sha256=key, sources=[])
            groups[key]['sources'].append({
                'path': relative, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'scenario': data.get('scenario'), 'weather': data.get('weather')})
    return {
        'purpose': 'historical_route_inventory_only',
        'scanned_config_files': scanned, 'complete_route_groups': len(groups),
        'groups_by_map': dict(Counter(g['map'] for g in groups.values())),
        'incomplete_config_files': incomplete, 'routes': list(groups.values()),
        'limitations': [
            'Exact geometry groups deduplicate configurations, not independent scenes.',
            'Only local results/ and repair_runs/ config.json files were inspected.',
            'Training camera metadata, missing archives, view overlap and occlusion remain unverified.',
            'No candidate is approved for held-out evaluation by this inventory.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    for name in ('results', 'repair_runs'):
        evidence = root / name
        if output == evidence or evidence in output.parents:
            parser.error('Output must be outside historical evidence directories')
    result = inventory(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k: result[k] for k in
                      ('scanned_config_files', 'complete_route_groups', 'groups_by_map')}))
    print('Incomplete configs:', len(result['incomplete_config_files']))


if __name__ == '__main__':
    main()
