"""Replay published diagnosis on copies; score answers only after analysis.

Standard library only. Does not start CARLA, load weights, or edit source runs.
Historical replay is reproducibility evidence, not a fresh held-out experiment.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
import sys
import tempfile
import time


LABELS = {'detection_drop': 'perception', 'geometry_bias': 'geometry_estimation',
          'hazard_clear': 'hazard_decision', 'brake_delay': 'control_execution'}
MODULES = list(LABELS.values())


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def check_alignment(run):
    """Reject missing files, duplicate frames and unsynchronized observers."""
    summary = read_json(run / 'summary.json')
    truth = read_json(run / 'visibility_truth.json')
    with (run / 'driving_log.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    frames = [int(r['frame']) for r in rows]
    if not frames or len(frames) != len(set(frames)):
        raise ValueError('Empty driving log or duplicate simulation frames')
    if frames != sorted(frames):
        raise ValueError('Simulation frames are not ordered')
    if len(rows) != len(truth) or len(rows) != summary['frames']:
        raise ValueError('Summary/log/truth frame counts disagree')
    for row, item in zip(rows, truth):
        if not (int(row['frame']) == int(row['camera_frame']) ==
                int(row['instance_mask_frame']) == item['frame'] == item['mask_frame']):
            raise ValueError('Camera, mask, log and truth frames disagree')
    # A missing file is not equivalent to a frame with zero detections.
    with (run / 'detections.csv').open(encoding='utf-8-sig', newline='') as f:
        known = set(frames)
        if any(int(row['frame']) not in known for row in csv.DictReader(f)):
            raise ValueError('Detection frame absent from driving log')
    return len(rows)


def score_case(design, report):
    """Only the scorer consumes fault labels and activation windows."""
    modules = report['suspected_modules']
    if len(modules) != len(set(modules)) or any(m not in MODULES for m in modules):
        raise ValueError('Invalid or duplicate suspected module')
    fault = design['fault']
    if fault not in LABELS and fault != 'none':
        raise ValueError('Unknown fault answer')
    expected = LABELS.get(fault)
    start = design['fault-start']
    end = start + design['fault-duration']
    in_window = [e for e in report['evidence'].get(expected, [])
                 if start <= e['sim_s'] < end] if expected else []
    return {'case_id': design['id'],
            'source': 'oracle_diagnostic' if design.get('oracle') else 'ordinary_model',
            'fault': fault, 'expected_module': expected, 'suspected_modules': modules,
            'category': ('undetermined' if not modules else
                         'single' if len(modules) == 1 else 'multiple'),
            'correct_module_only': bool(expected) and modules == [expected],
            'correct_with_in_window_evidence': bool(expected) and modules == [expected] and bool(in_window),
            'in_window_evidence_entries': len(in_window)}


def metrics(cases):
    faults = [c for c in cases if c['fault'] != 'none']
    controls = [c for c in cases if c['fault'] == 'none']
    nf = len(faults)
    nd = sum(c['category'] == 'single' for c in faults)
    nu = sum(c['category'] == 'undetermined' for c in faults)
    nm = sum(c['category'] == 'multiple' for c in faults)
    nk = sum(c['correct_with_in_window_evidence'] for c in faults)
    na = sum(bool(c['suspected_modules']) for c in controls)
    confusion = defaultdict(Counter)
    for case in cases:
        prediction = (case['suspected_modules'][0] if case['category'] == 'single'
                      else case['category'])
        if case['fault'] == 'none' and not case['suspected_modules']:
            prediction = 'no_supported_fault'
        confusion[case['expected_module'] or 'fault_free'][prediction] += 1
    return {'counts': {'Nf': nf, 'Nd': nd, 'Nk': nk, 'Nu': nu, 'Nm': nm,
                       'N0': len(controls), 'Na': na},
            'overall_localization_accuracy': ratio(nk, nf),
            'single_module_coverage': ratio(nd, nf),
            'conditional_accuracy': ratio(nk, nd),
            'undetermined_rate': ratio(nu, nf), 'multiple_suspect_rate': ratio(nm, nf),
            'false_alarm_rate': ratio(na, len(controls)),
            'module_only_accuracy': ratio(sum(c['correct_module_only'] for c in faults), nf),
            'confusion': {k: dict(v) for k, v in confusion.items()}}


def replay(batch, output, analyzer):
    design = read_json(batch / 'design.json')
    results = read_json(batch / 'results.json')
    cases = {c['id']: c for c in design['cases']}
    ids = [r['case_id'] for r in results]
    if len(cases) != len(design['cases']) or len(ids) != len(set(ids)) or set(ids) != set(cases):
        raise ValueError('Design/results contain duplicates, omissions or extra cases')
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for index, row in enumerate(results):
        # Never follow historical absolute paths from another computer.
        run = batch / row['case_id'] / PureWindowsPath(row['run_directory']).name
        if batch.resolve() not in run.resolve().parents:
            raise ValueError('Run path escapes evidence batch')
        count = check_alignment(run)
        archived = read_json(run / 'diagnosis_v4.json')
        if sha(run / 'diagnose_repaired_v4_snapshot.py') != archived['source_sha256']:
            raise ValueError('Archived analyzer snapshot hash mismatch')
        with tempfile.TemporaryDirectory(prefix='rq2_observer_') as temp:
            blinded = Path(temp)
            summary = read_json(run / 'summary.json')
            minimal = {key: summary[key] for key in ('scenario', 'collision_events', 'sim_duration_s')}
            (blinded / 'summary.json').write_text(json.dumps(minimal), encoding='utf-8')
            for name in ('visibility_truth.json', 'driving_log.csv', 'detections.csv'):
                shutil.copyfile(run / name, blinded / name)
            # No config, design, answers, or answer-bearing case directory name.
            started = time.perf_counter()
            subprocess.run([sys.executable, str(analyzer.resolve()), '--run', str(blinded)],
                           cwd=str(analyzer.parent), capture_output=True, text=True,
                           check=True, timeout=60)
            elapsed = time.perf_counter() - started
            report = read_json(blinded / 'diagnosis_v4.json')
        scored = score_case(cases[row['case_id']], report)
        scored.update(frames=count, collision=bool(summary['collision_events']),
                      analysis_wall_s_including_process_start=elapsed,
                      published_report_matches=all(report[k] == archived[k] for k in
                          ('suspected_modules', 'result', 'evidence', 'version', 'source_sha256')))
        # New outputs live outside the source evidence directories.
        report_dir = output / 'reports' / ('case_%03d' % index)
        report_dir.mkdir(parents=True)
        (report_dir / 'diagnosis_v4.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        records.append(scored)
    groups = {source: metrics([r for r in records if r['source'] == source])
              for source in sorted({r['source'] for r in records})}
    per_fault = {source: {fault: metrics([r for r in records if r['source'] == source and r['fault'] == fault])
                         for fault in LABELS} for source in groups}
    by_collision = {source: {str(collision): metrics([r for r in records
                      if r['source'] == source and r['collision'] == collision])
                      for collision in (False, True)} for source in groups}
    result = {'schema_version': 1, 'purpose': 'historical_offline_reproduction',
              'analyzer_sha256': sha(analyzer), 'reproducer_sha256': sha(Path(__file__)),
              'python_version': sys.version.split()[0], 'cases': records,
              'diagnosis_metrics': groups, 'per_fault': per_fault, 'by_collision': by_collision,
              'reproduced': len(records),
              'published_reports_matched': sum(r['published_report_matches'] for r in records),
              'mean_analysis_wall_s_including_process_start':
                  sum(r['analysis_wall_s_including_process_start'] for r in records) / len(records) if records else None,
              'scope': 'No CARLA reruns or new held-out trials. Truth-assisted offline observer. '
                       'Known labels only enter scoring. Input staging is functional blinding, '
                       'not an operating-system security boundary. Timing includes subprocess '
                       'startup and excludes validation, copies and simulator substitutions. '
                       'Correctness requires exact module plus evidence in injection window.'}
    (output / 'reproduction.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    lines = ['# RQ2 historical offline reproduction', '',
             'Published reports matched: %d/%d.' % (result['published_reports_matched'], len(records)), '',
             '| Source | Nk/Nf | Nd/Nf | Nu/Nf | Nm/Nf | False alarms |',
             '| --- | --- | --- | --- | --- | --- |']
    for source, group in groups.items():
        c = group['counts']
        lines.append('| %s | %d/%d | %d/%d | %d/%d | %d/%d | %d/%d |' %
                     (source, c['Nk'], c['Nf'], c['Nd'], c['Nf'], c['Nu'], c['Nf'],
                      c['Nm'], c['Nf'], c['Na'], c['N0']))
    lines.extend(['', result['scope'], ''])
    (output / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path, help='New directory; never overwritten')
    parser.add_argument('--analyzer', type=Path, default=Path(__file__).with_name('diagnose_repaired_v4.py'))
    args = parser.parse_args()
    # Generated results must never be placed inside the evidence tree.
    if args.output.resolve() == args.batch.resolve() or args.batch.resolve() in args.output.resolve().parents:
        parser.error('--output must be outside the evidence batch')
    result = replay(args.batch.resolve(), args.output.resolve(), args.analyzer.resolve())
    print(json.dumps({k: result[k] for k in ('reproduced', 'published_reports_matched', 'diagnosis_metrics')}, indent=2))


if __name__ == '__main__':
    main()
