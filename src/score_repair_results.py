"""Independent outcome/injection scorer. Labels enter HERE, never diagnosis.

Checks experiment completeness, input/snapshot integrity and frame alignment
before computing observed task outcomes. No result filtering by success.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

LABELS = {'detection_drop': 'perception', 'geometry_bias': 'geometry_estimation',
          'hazard_clear': 'hazard_decision', 'brake_delay': 'control_execution'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_run(batch, row):
    """Prefer extracted evidence beside results.json over historical host paths."""
    local = batch / row['case_id'] / Path(row['run_directory']).name
    return local if local.exists() else Path(row['run_directory'])


def summarize(batch, check_samples=True):
    design = json.loads((batch / 'design.json').read_text())
    protocol = json.loads((batch / 'protocol.json').read_text())
    results = json.loads((batch / 'results.json').read_text())
    expected = {c['id']: c for c in design['cases']}
    assert {r['case_id'] for r in results} == set(expected) and len(results) == len(expected)
    assert not any(r['status'] == 'error' for r in results)
    conditions = defaultdict(Counter)
    diagnosis = defaultdict(lambda: {'faults': Counter(), 'controls': Counter(), 'per_fault': defaultdict(Counter)})
    samples = frames = 0
    scoring_details = []
    for row in results:
        c = expected[row['case_id']]
        run = resolve_run(batch, row)
        diagnosis_file = run / 'diagnosis_v4.json'
        if diagnosis_file.exists():
            diagnosis_record = json.loads(diagnosis_file.read_text())
            assert sha(run / 'diagnose_repaired_v4_snapshot.py') == diagnosis_record['source_sha256']
            if 'diagnose_repaired_v4.py' in protocol['sources']:
                assert diagnosis_record['source_sha256'] == protocol['sources']['diagnose_repaired_v4.py']
        else:
            diagnosis_file = run / 'diagnosis_v3.json'
        s = json.loads((run / 'summary.json').read_text())
        cfg = json.loads((run / 'config.json').read_text())
        assert s['status'] == row['status'] and bool(s['collision_events']) == row['collision']
        assert cfg['weather_verified_after_settling'] and cfg['weather'] == c['weather']
        assert cfg['controller']['variant'] == c['controller']
        assert cfg['detector']['sha256'] == protocol['weights'][str(Path(c['weights']).resolve())]
        runner_name=protocol.get('runner_script','run_repaired_scenarios.py')
        assert sha(run / 'runner_snapshot.py') == cfg['script_sha256'] == protocol['sources'][runner_name]
        assert sha(run / 'control_modules_snapshot.py') == cfg['control_modules_sha256'] == protocol['sources']['control_modules.py']
        if 'predictive_control_sha256' in cfg:
            assert sha(run/'predictive_control_snapshot.py')==cfg['predictive_control_sha256']==protocol['sources']['predictive_control.py']
        assert ('ORACLE' in cfg['perception_source']) == bool(c.get('oracle'))
        with (run / 'driving_log.csv').open(encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        truth = json.loads((run / 'visibility_truth.json').read_text())
        assert len(rows) == len(truth) == s['frames']
        for r, t in zip(rows, truth):
            assert int(r['frame']) == int(r['camera_frame']) == int(r['instance_mask_frame']) == t['frame'] == t['mask_frame']
        frames += len(rows)
        if s['status'] == 'completed':
            assert float(rows[-1]['progress_m']) >= 68 and not s['collision_events']
        if s['status'] == 'safe_stop':
            assert c['scenario'] == 'stationary_vehicle' and not s['collision_events']
            assert all(r['state'] == 'WAIT' and float(r['speed_kmh']) < .72 for r in rows[-20:])
            assert float(rows[-1]['other_gt_longitudinal_m_eval_only']) > 3
        manifest = json.loads((run / 'capture_manifest.json').read_text())
        for item in manifest['samples']:
            assert item['frame'] == item['mask_frame']
            if check_samples:
                for kind, ext, key in [('images', '.jpg', 'image_sha256'), ('labels', '.txt', 'label_sha256')]:
                    assert sha(run / 'ground_truth_samples' / kind / (item['stem'] + ext)) == item[key]
            samples += 1
        key = cfg['detector']['weights'] + '@' + cfg['detector']['sha256'][:12] + '/' + c['controller'] + '/' + c['weather']
        count = conditions[key]
        count['trials'] += 1
        count[s['status']] += 1
        count['task_success'] += s['task_success']
        count['collision_trials'] += bool(s['collision_events'])
        count['route_completed'] += s['success_reached_goal_without_collision']
        if 'fault' in c:
            # This scorer alone compares blind diagnosis to held-out labels.
            d = json.loads(diagnosis_file.read_text())
            modules = d['suspected_modules']
            source = 'oracle_diagnostic' if c.get('oracle') else 'ordinary_model'
            group = diagnosis[source]
            fault = c['fault']
            if fault == 'none':
                group['controls']['trials'] += 1
                group['controls']['false_positive'] += bool(modules)
                group['controls']['negative_correct'] += not modules
            else:
                start, end = c['fault-start'], c['fault-start'] + c['fault-duration']
                in_window = [e for e in d['evidence'].get(LABELS[fault], []) if start <= e['sim_s'] < end]
                exact = modules == [LABELS[fault]] and bool(in_window)
                uncertain = len(modules) != 1
                active = [r for r in rows if start <= float(r['sim_s']) < end]
                signature = 0
                if fault == 'brake_delay':
                    signature = sum(float(r['requested_brake']) >= .5 and float(r['brake']) < .1 for r in active)
                elif fault == 'hazard_clear':
                    signature = sum(r['raw_hazard'] == 'True' and r['hazard'] == 'False' for r in active)
                elif fault == 'detection_drop':
                    by_frame = {t['frame']: t for t in truth}
                    signature = sum(int(r['detections']) == 0 and any(g['class_id'] == 0 and g['visible_pixels'] >= 100
                        for g in by_frame[int(r['frame'])]['visible_boxes']) for r in active)
                elif fault == 'geometry_bias' and (run / 'detections.csv').exists():
                    with (run / 'detections.csv').open(encoding='utf-8-sig') as f:
                        for box in csv.DictReader(f):
                            if not start <= float(box['sim_s']) < end or box['class_name'] not in ('vehicle', 'pedestrian'):
                                continue
                            h = 1.5 if box['class_name'] == 'vehicle' else 1.7
                            depth = h * 400 / max(float(box['y2']) - float(box['y1']), 1)
                            raw = ((float(box['x1']) + float(box['x2'])) / 2 - 400) * depth / 400
                            signature += abs(float(box['estimated_lateral_m']) - raw - 6) < 1e-5
                scoring_details.append({'case_id': row['case_id'], 'source': source, 'fault_answer': fault,
                    'suspected_modules': modules, 'exact_label_and_in_window_evidence': exact,
                    'in_window_evidence_entries': len(in_window), 'observed_interface_signature_frames_or_boxes': signature,
                    'signature_scope': 'For model detection_drop, zero post-interface output with a visible class is an observed signature; it alone cannot prove the pre-drop detector would have produced a box. Oracle input is known visible truth.'})
                for bucket in [group['faults'], group['per_fault'][fault]]:
                    bucket['trials'] += 1
                    bucket['exact_correct'] += exact
                    bucket['single_supported'] += len(modules) == 1
                    bucket['uncertain_or_no_support'] += uncertain
                    bucket['wrong_single'] += len(modules) == 1 and not exact
                    bucket['with_in_window_evidence'] += bool(in_window)
                    bucket['with_observed_interface_signature'] += signature > 0
    metrics = {}
    for source, group in diagnosis.items():
        faults, controls = group['faults'], group['controls']
        metrics[source] = {'fault_counts': dict(faults), 'control_counts': dict(controls),
            'accuracy': faults['exact_correct'] / faults['trials'] if faults['trials'] else None,
            'single_module_coverage': faults['single_supported'] / faults['trials'] if faults['trials'] else None,
            'false_positive_rate': controls['false_positive'] / controls['trials'] if controls['trials'] else None,
            'per_fault': {k: dict(v) for k,v in group['per_fault'].items()}}
    interaction_check=None
    if 'predictive_control.py' in protocol['sources'] and design['stage'] in ('development','confirmation'):
        from audit_repair_interactions import audit
        interaction_check=audit(batch,partial=True)
    return {'batch': batch.name, 'stage': design['stage'], 'planned': len(expected), 'valid': len(results),
        'scorer_sha256': sha(Path(__file__)),
        'scoring_protocol': 'Exact module plus supporting evidence within held-out injection window; all injected cases retained. Coverage counts single-module outputs; false positives count any module on no-injection controls.',
        'status_counts': dict(Counter(r['status'] for r in results)), 'task_success': sum(r['task_success'] for r in results),
        'collision_trials': sum(r['collision'] for r in results), 'conditions': {k: dict(v) for k,v in conditions.items()},
        'diagnosis_metrics': metrics, 'diagnosis_case_scoring': scoring_details,'interaction_engagement':interaction_check,
        'audited_frames': frames, 'audited_capture_samples': samples,
        'scope': 'Observed simulator configurations only. Scripted traffic and map-assisted steering. No learned driving policy, real-road or population-safety claim.'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = summarize(a.batch)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    engagement=result['interaction_engagement']
    if engagement is not None:assert engagement['observed']==engagement['checked'],'An intended interaction was not actually exercised; inspect saved audit'


if __name__ == '__main__':
    main()
