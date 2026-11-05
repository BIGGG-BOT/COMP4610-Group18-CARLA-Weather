import math,unittest
from predictive_control import PedestrianMotion


class MotionTests(unittest.TestCase):
    def episode(self,velocity):
        tracker=PedestrianMotion();hits=[]
        for i in range(30):
            t=i*.05;depth=20-4*t;lat=-3.2+velocity*t
            cx=400+400*lat/depth;h=1.7*400/depth
            # Height/scale jitter must not look like a walking roadside person.
            scale=1+.08*math.sin(t*15)
            d=dict(class_name='pedestrian',confidence=.9,box=[cx-8,250-h,cx+8,250],
                   estimated_distance_m=depth*scale,estimated_lateral_m=lat*scale)
            risk,_=tracker.update([d],t,4.)
            if risk:hits.append((t,lat))
        return hits

    def test_ego_approach_and_scale_jitter_do_not_move_static_person(self):
        self.assertEqual(self.episode(0),[])

    def test_crossing_is_anticipated_before_original_center_boundary(self):
        hits=self.episode(1.)
        self.assertTrue(hits)
        self.assertLess(hits[0][1],-1.9)

    def test_person_walking_away_does_not_trigger_crossing_prediction(self):
        self.assertEqual(self.episode(-1.),[])


if __name__=='__main__':unittest.main()
