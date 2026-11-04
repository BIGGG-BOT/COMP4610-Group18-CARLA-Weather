import unittest
from diagnose_run import analyze

class DiagnosisTests(unittest.TestCase):
    def row(self,**kw):
        row=dict(frame=100,sim_s=5,speed_kmh=10,brake=0,hazard=False,detections=0)
        row.update(kw)
        return row
    def test_faultfree_no_accusation(self):
        self.assertEqual(analyze([self.row()],[],[])['suspected_modules'],[])
    def test_actuator_mismatch(self):
        report=analyze([self.row(requested_brake=1)],[],[])
        self.assertEqual(report['suspected_modules'],['control_execution'])
    def test_suppressed_hazard(self):
        report=analyze([self.row(raw_hazard=True)],[],[])
        self.assertIn('hazard_decision',report['suspected_modules'])
    def test_border_does_not_claim_unique_geometry_root(self):
        report=analyze([self.row()],[dict(frame=100,estimated_distance_m=8,estimated_lateral_m=-1.92)],[{'frame':100}])
        self.assertEqual(report['suspected_modules'],['geometry_or_hazard_policy'])
    def test_no_rows_is_undetermined(self):
        self.assertEqual(analyze([],[],[])['result'],'undetermined')
    def test_old_interface_error_outside_collision_window_is_excluded(self):
        report=analyze([self.row(frame=10,requested_brake=1),self.row(frame=100)],[],[{'frame':100}])
        self.assertEqual(report['result'],'undetermined')
    def test_direct_interface_evidence_outranks_weak_temporal_cues(self):
        rows=[self.row(frame=99,hazard=True,brake=1,detections=1),self.row(requested_brake=1)]
        report=analyze(rows,[],[])
        self.assertEqual(report['suspected_modules'],['control_execution'])
        self.assertIn('hazard_decision',report['all_candidate_modules'])
    def test_traffic_light_disappearance_does_not_count_as_vehicle_gap(self):
        rows=[self.row(frame=99,detections=1),self.row()]
        boxes=[dict(frame=99,class_name='traffic_light')]
        report=analyze(rows,boxes,[{'frame':100}])
        self.assertNotIn('perception',report['suspected_modules'])
    def test_vehicle_gap_is_detected_even_when_traffic_light_remains(self):
        rows=[self.row(frame=99,detections=2),self.row(detections=1)]
        boxes=[dict(frame=99,class_name='traffic_light'),dict(frame=99,class_name='vehicle'),dict(frame=100,class_name='traffic_light')]
        report=analyze(rows,boxes,[{'frame':100}])
        self.assertIn('perception',report['suspected_modules'])

if __name__=='__main__':unittest.main()
