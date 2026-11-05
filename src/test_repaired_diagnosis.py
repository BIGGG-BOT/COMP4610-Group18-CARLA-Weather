"""Regression checks for risk relevance, ambiguity and answer independence."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ObserverDiagnosisTests(unittest.TestCase):
    def run_observer(self, samples, collision=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Intentionally invalid: diagnosis must never open injection answers.
            (root / 'config.json').write_text('DO NOT READ: INJECTION ANSWER', encoding='utf-8')
            (root / 'summary.json').write_text(json.dumps({'scenario': 'stationary_vehicle',
                'collision_events': int(collision), 'sim_duration_s': 3.0}))
            rows = []; boxes = []; truth = []
            for i, sample in enumerate(samples):
                row = dict(frame=i, sim_s=float(i), requested_brake=0, brake=0,
                           raw_hazard=False, hazard=False, speed_kmh=20)
                row.update(sample.get('row', {})); rows.append(row)
                truth.append(dict(frame=i, target_depth_m=10, target_lateral_m=0,
                    visible_boxes=[dict(class_id=0, visible_pixels=1000, box=[340,200,460,300])],
                    predicted_overlap_2s_eval_only=sample.get('risk', True)))
                if not sample.get('missing'):
                    boxes.append(dict(frame=i, class_name='vehicle', x1=340,y1=200,x2=460,y2=300,
                                      estimated_lateral_m=sample.get('lateral', 0)))
            for name, data in [('driving_log.csv', rows), ('detections.csv', boxes)]:
                if data:
                    with (root / name).open('w', newline='') as f:
                        writer = csv.DictWriter(f, fieldnames=list(data[0]))
                        writer.writeheader(); writer.writerows(data)
            (root / 'visibility_truth.json').write_text(json.dumps(truth))
            proc = subprocess.run([sys.executable, str(Path(__file__).with_name('diagnose_repaired_v4.py')),
                '--run', str(root)], capture_output=True, text=True, check=True)
            return json.loads(proc.stdout)

    def test_irrelevant_early_geometry_does_not_accuse_successful_run(self):
        report = self.run_observer([{'lateral': 6, 'risk': False}])
        self.assertEqual(report['suspected_modules'], [])

    def test_natural_competing_candidates_remain_ambiguous(self):
        report = self.run_observer([{}, {'missing': True}], collision=True)
        self.assertEqual(report['suspected_modules'], ['hazard_decision', 'perception'])
        self.assertEqual(report['result'], 'multiple_or_uncertain')

    def test_direct_command_contradiction_outranks_observation_candidates(self):
        report = self.run_observer([{'row': {'requested_brake': 1}, 'missing': True}], collision=True)
        self.assertEqual(report['suspected_modules'], ['control_execution'])


if __name__ == '__main__':
    unittest.main()
