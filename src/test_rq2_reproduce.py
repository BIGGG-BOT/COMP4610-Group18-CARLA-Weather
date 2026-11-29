"""Check abstention denominators, controls, evidence windows and alignment."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from rq2_reproduce import check_alignment, metrics, score_case


class ScoringTests(unittest.TestCase):
    def case(self, fault='geometry_bias', modules=None, evidence_time=3):
        design = dict(id='opaque', fault=fault, oracle=False,
                      **{'fault-start': 2, 'fault-duration': 4})
        report = {'suspected_modules': modules or [],
                  'evidence': {'geometry_estimation': [{'sim_s': evidence_time}]}}
        return score_case(design, report)

    def test_multiple_and_abstention_stay_in_primary_denominator(self):
        cases = [self.case(modules=['geometry_estimation']), self.case(),
                 self.case(modules=['geometry_estimation', 'perception'])]
        result = metrics(cases)
        self.assertEqual(result['counts'], dict(Nf=3, Nd=1, Nk=1, Nu=1, Nm=1, N0=0, Na=0))
        self.assertEqual(result['overall_localization_accuracy'], 1/3)
        self.assertEqual(result['conditional_accuracy'], 1)
        self.assertIsNone(result['false_alarm_rate'])

    def test_outside_or_at_end_of_window_does_not_count_as_correct(self):
        for t in (1.9, 6):
            case = self.case(modules=['geometry_estimation'], evidence_time=t)
            self.assertTrue(case['correct_module_only'])
            self.assertFalse(case['correct_with_in_window_evidence'])

    def test_multiple_suspects_on_control_count_as_false_alarm(self):
        result = metrics([self.case('none'), self.case('none', ['geometry_estimation', 'perception'])])
        self.assertEqual(result['false_alarm_rate'], .5)
        self.assertEqual(result['confusion']['fault_free']['no_supported_fault'], 1)
        self.assertIsNone(result['overall_localization_accuracy'])
        self.assertIsNone(result['conditional_accuracy'])

    def test_missing_truth_frame_is_invalid_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'summary.json').write_text(json.dumps({'frames': 1}))
            (root/'visibility_truth.json').write_text(json.dumps([{'frame': 2, 'mask_frame': 2}]))
            with (root/'driving_log.csv').open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['frame', 'camera_frame', 'instance_mask_frame'])
                writer.writerow([1, 1, 1])
            with self.assertRaisesRegex(ValueError, 'frames disagree'):
                check_alignment(root)


if __name__ == '__main__':
    unittest.main()
