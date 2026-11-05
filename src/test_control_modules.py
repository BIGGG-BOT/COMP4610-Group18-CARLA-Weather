import unittest
from control_modules import estimate,hazards,sweep_overlap
class ControlTests(unittest.TestCase):
    def test_vehicle_body_enters_path_before_center(self):
        d={'class_name':'vehicle','box':[100,200,400,300]};estimate([d])
        self.assertFalse(hazards([d],'reference')[0]);self.assertTrue(hazards([d],'footprint')[0])
    def test_vehicle_fully_outside_path_does_not_block(self):
        d={'class_name':'vehicle','box':[650,200,740,300]};estimate([d]);self.assertFalse(hazards([d],'footprint')[0])
    def test_swept_crossing_and_separating(self):
        self.assertTrue(sweep_overlap(0,0,10,-4,-5,2,3,2,2))
        self.assertFalse(sweep_overlap(0,0,10,-4,5,-2,3,2,2))
if __name__=='__main__':unittest.main()
