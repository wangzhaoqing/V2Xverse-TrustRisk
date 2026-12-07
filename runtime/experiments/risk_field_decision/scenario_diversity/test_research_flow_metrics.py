import math
import unittest
from research_flow_metrics import measure


class FlowMetrics(unittest.TestCase):
    def test_known_constant_acceleration(self):
        rows=[dict(time=i*.2,speed=i*.4,yaw=0.,brake=0.,level=2) for i in range(21)]
        r=measure(rows)
        self.assertAlmostEqual(r['acceleration_mps2']['rms'],2.)
        self.assertLess(r['jerk_mps3']['maximum'],1e-12)
        self.assertAlmostEqual(r['actual_distance_m'],16.)

    def test_brake_edges_and_stationary_duration(self):
        rows=[dict(time=i*.2,speed=0.,yaw=0.,brake=b,level=0) for i,b in enumerate([0,1,1,0,1,1])]
        r=measure(rows)
        self.assertEqual(r['l0_full_brake_entries'],2)
        self.assertEqual(r['stop_episodes_at_least_500ms'],1)
        self.assertAlmostEqual(r['longest_stop_episode_s'],1.)

    def test_yaw_wrap_does_not_create_spurious_acceleration(self):
        rows=[dict(time=0.,speed=2.,yaw=math.radians(179),brake=0.,level=0),
              dict(time=.2,speed=2.,yaw=math.radians(-179),brake=0.,level=0)]
        self.assertAlmostEqual(measure(rows)['lateral_acceleration_mps2']['rms'],math.radians(20))

    def test_gap_not_imputed_as_continuous_motion(self):
        rows=[dict(time=t,speed=v,yaw=0.,brake=0.,level=0) for t,v in [(0,0),(.2,1),(10,10),(10.2,10)]]
        r=measure(rows)
        self.assertEqual(r['clock_gaps_over_250ms'],1)
        self.assertEqual(r['jerk_mps3']['samples'],0)
        self.assertAlmostEqual(r['measured_seconds'],.4)


if __name__=='__main__':unittest.main()
