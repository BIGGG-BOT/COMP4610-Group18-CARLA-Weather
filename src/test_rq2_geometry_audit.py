import unittest
from rq2_geometry_audit import residual, episodes


class ContractTests(unittest.TestCase):
    def row(self, **changes):
        row = dict(class_name='vehicle', x1=340, y1=200, x2=460, y2=300,
                   estimated_distance_m=6, estimated_lateral_m=0)
        row.update(changes)
        return row

    def test_natural_physical_height_error_is_not_interface_violation(self):
        # Actual actor distance could differ from 6m; it is not an input here.
        self.assertTrue(residual(self.row())['consistent'])

    def test_lateral_output_corruption_is_detected(self):
        result = residual(self.row(estimated_lateral_m=6))
        self.assertFalse(result['consistent'])
        self.assertEqual(result['lateral_residual_m'], 6)

    def test_wrong_depth_output_not_hidden_by_unchanged_lateral(self):
        self.assertFalse(residual(self.row(estimated_distance_m=7))['consistent'])

    def test_roundoff_allowed_but_nonfinite_and_invalid_boxes_rejected(self):
        self.assertTrue(residual(self.row(estimated_lateral_m=1e-6))['consistent'])
        for changes in (dict(estimated_distance_m='nan'), dict(x2=300)):
            with self.assertRaises(ValueError):
                residual(self.row(**changes))

    def test_episodes_deduplicate_boxes_and_preserve_gaps(self):
        groups = episodes([(3, .15), (1, .05), (1, .05), (2, .1), (5, .25)])
        self.assertEqual([g['frames'] for g in groups], [3, 1])
        self.assertAlmostEqual(groups[0]['span_s'], .1)

    def test_pedestrian_contract_uses_different_height(self):
        self.assertTrue(residual(self.row(class_name='pedestrian', estimated_distance_m=6.8))['consistent'])


if __name__ == '__main__':
    unittest.main()
