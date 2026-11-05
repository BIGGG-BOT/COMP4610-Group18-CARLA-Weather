"""Turn blind diagnosis of natural collisions into explicit matched replays.

Diagnosis selects candidate modules; this orchestrator never trains a model.
It verifies the proposed, already-trained data repair and control repair by
separate substitutions. Truth-box substitution is diagnostic, not a repair.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from score_repair_results import resolve_run
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def plan(batch, output, weights, training_record, baseline=None):
    rows = json.loads((batch / 'results.json').read_text())
    candidates = [r for r in rows if r['collision'] and r['case']['controller'] == 'reference']
    for row in candidates:
        diagnostic_path = resolve_run(batch,row) / 'diagnosis_v4.json'
        if diagnostic_path.exists():
            row['suspected_modules'] = json.loads(diagnostic_path.read_text())['suspected_modules']
    candidates.sort(key=lambda r: (r['case']['speed'] != 15, 'old_mixed' not in r['case_id'], r['case_id']))
    chosen = []
    for row in candidates:
        if not chosen or (row['case']['speed'] != chosen[0]['case']['speed'] and
                          row['suspected_modules'] != chosen[0]['suspected_modules']):
            chosen.append(row)
        if len(chosen) == 2:
            break
    if len(chosen) < 2:
        for row in candidates:
            if row not in chosen and (not chosen or row['case']['speed'] != chosen[0]['case']['speed']):
                chosen.append(row)
                break
    assert chosen, 'No natural reference collision available; do not fabricate a workflow'
    cases = []
    sources = []
    for i, row in enumerate(chosen):
        run = resolve_run(batch,row)
        diagnosis = json.loads((run / 'diagnosis_v4.json').read_text())
        sources.append({'source_case': row['case_id'], 'run': str(run), 'diagnosis': diagnosis,
                        'intervention_selection': 'Perception candidate -> visible-box substitution; hazard candidate -> footprint policy; both kept separate from the real-model repair.'})
        base = copy.deepcopy(row['case'])
        if baseline is not None:
            cfg = json.loads((run / 'config.json').read_text())
            assert hashlib.sha256(baseline.read_bytes()).hexdigest() == cfg['detector']['sha256'], 'Baseline checkpoint differs from the natural failure'
            base['weights'] = str(baseline.resolve())
        assert Path(base['weights']).exists(), 'Locate the original failed checkpoint with --baseline'
        variants = [('source_repeat', {}), ('visible_mask_same_controller', {'oracle': True}),
                    ('source_model_center_hold', {'controller': 'hold'}),
                    ('visible_mask_center_hold', {'oracle': True, 'controller': 'hold'}),
                    ('source_model_footprint', {'controller': 'footprint'}),
                    ('visible_mask_footprint', {'oracle': True, 'controller': 'footprint'})]
        if Path(base['weights']).resolve() != weights.resolve():
            variants += [('curriculum_same_controller', {'weights': str(weights)}),
                         ('curriculum_footprint', {'weights': str(weights), 'controller': 'footprint'})]
        for name, change in variants:
            c = dict(base)
            c.update(change)
            c['id'] = f'source{i}_{name}'
            cases.append(c)
    design = {'stage': 'natural_workflow', 'cases': cases,
        'training_record': str(training_record.resolve()),
        'sources': sources, 'scope': 'Local, matched interventions. No globally unique cause inferred.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    assert not output.exists()
    output.write_text(json.dumps(design, indent=2), encoding='utf-8')
    print('Automatic natural-collision plan:', len(chosen), 'sources;', len(cases), 'replays')


def report(batch, output):
    design = json.loads((batch / 'design.json').read_text())
    rows = json.loads((batch / 'results.json').read_text())
    assert len(rows) == len(design['cases']) and all(r['status'] != 'error' for r in rows)
    results = []
    for i, source in enumerate(design['sources']):
        variants = {r['case_id'].split('_', 1)[1]: {'status': r['status'], 'collision': r['collision'],
            'task_success': r['task_success'], 'suspected_modules': r['suspected_modules'],
            'run': r['run_directory']} for r in rows if r['case_id'].startswith(f'source{i}_')}
        repeat = variants['source_repeat']
        oracle = variants['visible_mask_same_controller']
        repaired = variants.get('curriculum_footprint', variants['source_model_footprint'])
        oracle_hold = variants['visible_mask_center_hold']
        oracle_foot = variants['visible_mask_footprint']
        old_foot = variants['source_model_footprint']
        findings=[]
        if not repeat['collision']:
            findings.append('Natural collision did not reproduce; causal contribution remains unconfirmed.')
        else:
            if oracle['task_success']:
                findings.append('Replacing only perception output prevented this reproduced collision and completed the task.')
            elif oracle['collision']:
                findings.append('Perception replacement alone did not prevent collision; a perception-only diagnosis is incomplete for this configuration.')
            else:
                findings.append('Perception replacement avoided collision but did not complete the task; this is not a successful repair.')
            if oracle['collision'] and oracle_hold['task_success']:
                findings.append('With fixed visible boxes, temporal holding alone prevented the failure.')
            if oracle_hold['collision'] and oracle_foot['task_success']:
                findings.append('With identical visible boxes and identical 0.75s holding, the footprint hazard rule prevented collision; this isolates a hazard-policy contribution.')
            if old_foot['collision'] and variants.get('curriculum_footprint', {}).get('task_success'):
                findings.append('With identical footprint control, the real curriculum detector prevented a collision of the old detector; detector change contributes locally.')
        results.append({'source': source, 'variants': variants,
            'natural_collision_reproduced': repeat['collision'],
            'perception_substitution_alone_prevented_collision': repeat['collision'] and not oracle['collision'],
            'real_model_repair_task_success': repaired['task_success'],
            'automatically_resolved_local_findings': findings,
            'interpretation': 'Only the changed interface is replaced in each comparison. Oracle success is evidence of local perception contribution, not proof that the learned detector is fixed. Ordinary-model task success is checked separately.'})
    record = {'sources': results, 'scope': 'Finite simulator evidence, observer-assisted post-run diagnosis. Candidate attribution and local causal contribution, not universal unique root-cause identification.'}
    output.write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(record, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--weights', type=Path)
    p.add_argument('--baseline',type=Path,help='Portable path to the failed checkpoint; hash must match source runs')
    p.add_argument('--training-record',type=Path,default=ROOT/'training_runs/curriculum_repair_20261105/experiment.json')
    p.add_argument('--report', action='store_true')
    a = p.parse_args()
    if a.report:
        report(a.batch, a.output)
    else:
        assert a.weights is not None
        plan(a.batch, a.output, a.weights, a.training_record, a.baseline)


if __name__ == '__main__':
    main()
