"""Offline geometry-contract audit; no injection answers enter audit_run.

The frozen contract mirrors control_modules.estimate (800px, focal 400px).
An interface inconsistency is not a globally unique collision cause.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import statistics
from rq2_reproduce import check_alignment, read_json, sha

CONTRACT = {'width_px': 800, 'focal_px': 400, 'height_m': {'vehicle': 1.5, 'pedestrian': 1.7},
            'abs_tol_m': 0.0001, 'rel_tol': 0.000001,
            'scope': 'Published monocular estimator arithmetic only; not physical ground truth.'}


def residual(row):
    """Check both distance and lateral output; reject invalid numerical input."""
    name = row['class_name']
    if name not in CONTRACT['height_m']:
        return None
    values = [float(row[k]) for k in ('x1', 'y1', 'x2', 'y2',
                                      'estimated_distance_m', 'estimated_lateral_m')]
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Non-finite geometry input/output')
    x1, y1, x2, y2, actual_z, actual_lat = values
    if x2 <= x1 or y2 <= y1:
        raise ValueError('Invalid box bounds')
    z = CONTRACT['height_m'][name] * CONTRACT['focal_px'] / max(y2-y1, 1)
    lateral = ((x1+x2)/2-CONTRACT['width_px']/2) * z / CONTRACT['focal_px']
    consistent = all(math.isclose(a, b, abs_tol=CONTRACT['abs_tol_m'], rel_tol=CONTRACT['rel_tol'])
                     for a, b in ((actual_z, z), (actual_lat, lateral)))
    return {'expected_distance_m': z, 'expected_lateral_m': lateral,
            'distance_residual_m': actual_z-z, 'lateral_residual_m': actual_lat-lateral,
            'consistent': consistent}


def episodes(points):
    """Summarize contiguous alarm frames; span is last minus first timestamp."""
    groups = []
    for frame, sim_s in sorted(set(points)):
        if not groups or frame != groups[-1][-1][0]+1:
            groups.append([])
        groups[-1].append((frame, sim_s))
    return [{'start_frame': g[0][0], 'end_frame': g[-1][0], 'frames': len(g),
             'start_s': g[0][1], 'end_s': g[-1][1], 'span_s': g[-1][1]-g[0][1]}
            for g in groups]


def audit_run(run):
    """Read only observed interface files and existing diagnostic evidence."""
    if sha(run/'control_modules_snapshot.py') != sha(Path(__file__).with_name('control_modules.py')):
        raise ValueError('Estimator snapshot differs from frozen geometry contract source')
    frame_count = check_alignment(run)
    with (run/'detections.csv').open(encoding='utf-8-sig', newline='') as f:
        boxes = list(csv.DictReader(f))
    points, violations, trace = [], [], []
    for row in boxes:
        result = residual(row)
        if result is None:
            continue
        entry = dict(frame=int(row['frame']), sim_s=float(row['sim_s']),
                     class_name=row['class_name'], **result)
        trace.append(entry)
        if not result['consistent']:
            points.append((entry['frame'], entry['sim_s']))
            violations.append(entry)
    diag = read_json(run/'diagnosis_v4.json')
    onsets = {module: min(e['sim_s'] for e in items) for module, items in diag['evidence'].items() if items}
    return {'frames': frame_count, 'checked_boxes': len(trace), 'violation_boxes': len(violations),
            'violation_frames': len(set(f for f, _ in points)), 'episodes': episodes(points),
            'median_lateral_residual_m': statistics.median(v['lateral_residual_m'] for v in violations) if violations else None,
            'v4_suspected_modules_unchanged': diag['suspected_modules'], 'v4_evidence_onsets_s': onsets,
            'input_hashes': {name: sha(run/name) for name in
                ('driving_log.csv', 'detections.csv', 'visibility_truth.json', 'summary.json', 'diagnosis_v4.json')}}, trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.resolve() == a.batch.resolve() or a.batch.resolve() in a.output.resolve().parents:
        p.error('Output must be outside evidence batch')
    a.output.mkdir(parents=True, exist_ok=False)
    rows = read_json(a.batch/'results.json')
    records = []
    for index, row in enumerate(rows):
        run = a.batch/row['case_id']/PureWindowsPath(row['run_directory']).name
        if a.batch.resolve() not in run.resolve().parents:
            raise ValueError('Run escapes evidence batch')
        record, trace = audit_run(run)
        # Only after observation analysis, attach scoring labels separately.
        record.update(case_id=row['case_id'])
        records.append(record)
        if trace:
            with (a.output/('trace_%03d.csv' % index)).open('w', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(trace[0]))
                writer.writeheader(); writer.writerows(trace)
    design = {c['id']: c for c in read_json(a.batch/'design.json')['cases']}
    if len(records) != len(design) or {r['case_id'] for r in records} != set(design):
        raise ValueError('Design/results mismatch')
    for r in records:
        c = design[r['case_id']]
        r['scoring_only'] = {'fault': c['fault'], 'oracle': c.get('oracle', False)}
    summary = {}
    for oracle in (False, True):
        group = [r for r in records if r['scoring_only']['oracle'] == oracle]
        geom = [r for r in group if r['scoring_only']['fault'] == 'geometry_bias']
        other = [r for r in group if r['scoring_only']['fault'] != 'geometry_bias']
        summary['oracle' if oracle else 'ordinary_model'] = {
            'geometry_cases': len(geom), 'geometry_cases_with_contract_alarm': sum(bool(r['episodes']) for r in geom),
            'other_cases': len(other), 'other_cases_with_contract_alarm': sum(bool(r['episodes']) for r in other)}
    out = {'purpose': 'posthoc_historical_geometry_contract_audit', 'contract': CONTRACT,
           'audit_source_sha256': sha(Path(__file__)),
           'estimator_source_sha256': sha(Path(__file__).with_name('control_modules.py')),
           'summary': summary, 'runs': records,
           'limits': 'Posthoc analysis of public development logs, not held-out evaluation. '
                     'No changed v4 localization score or new CARLA intervention. '
                     'Contract alarm does not establish physical error, actor identity or collision causality.'}
    (a.output/'geometry_audit.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
