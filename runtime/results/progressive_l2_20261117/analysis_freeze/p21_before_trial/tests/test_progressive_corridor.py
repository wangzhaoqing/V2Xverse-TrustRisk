"""Complete-path preferences must see dead ends without taking safety authority."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'simulation/leaderboard'))
from variants.progressive_l2.l2_field.corridor import CompleteCorridorPreference


def track(source='fused', x=0., y=12., **changes):
    value=dict(source=source,id=1,xy=[[x,y]]*11,extent=[2.,1.],yaw=0.,
               confidence=.9,hits=20,corroborated_stationary=False,sigma=[.5]*11)
    value.update(changes)
    return value


def field(*tracks):
    return NS(tracks=list(tracks),dt=.2)


def path(points, speed=4.):
    return NS(path=NS(points=np.asarray(points)),command_speed=speed,
              waypoints=np.column_stack((np.zeros(10),np.linspace(.2,2.,10))))


class CompleteCorridorTests(unittest.TestCase):
    extent=(2.45,1.06)

    def test_lateral_bypass_preferred_to_identical_short_term_dead_end(self):
        scorer=CompleteCorridorPreference(field(track()),self.extent)
        straight=path([[0.,2.],[0.,8.],[0.,20.]])
        # The entire lateral manoeuvre has supported geometry; the first 2 s
        # may be identical to another speed profile and cannot reveal its tail.
        bypass=path([[0.,2.],[-3.5,8.],[-3.5,20.]])
        blocked=scorer.score(straight);clear=scorer.score(bypass)
        self.assertGreater(blocked['cost'],3.)
        self.assertEqual(clear['cost'],0.)
        self.assertGreater(clear['min_enclosing_sat_gap_m'],0.)
        self.assertFalse(blocked['hard_veto'])
        self.assertFalse(blocked['timed_collision_certificate'])

    def test_every_independent_source_can_supply_the_corridor_obstacle(self):
        for source in ('fused','ego','rsu'):
            scorer=CompleteCorridorPreference(field(track(source)),self.extent)
            score=scorer.score_geometry([[0.,20.]])
            self.assertGreater(score['cost'],0.)
            self.assertEqual([h['source'] for h in score['hypotheses']],[source])

    def test_duplicate_views_do_not_multiply_the_route_penalty(self):
        item=track('ego')
        one=CompleteCorridorPreference(field(item),self.extent).score_geometry([[0.,20.]])
        duplicate=copy.deepcopy(item);duplicate['source']='rsu'
        both=CompleteCorridorPreference(field(item,duplicate),self.extent).score_geometry([[0.,20.]])
        self.assertEqual(one['cost'],both['cost'])
        self.assertEqual(len(both['hypotheses']),2)

    def test_complete_predicted_motion_is_retained_between_forecast_knots(self):
        moving=track('rsu',xy=[[-5.,8.],[5.,8.]])
        scorer=CompleteCorridorPreference(field(moving),self.extent,spacing=.1)
        score=scorer.score_geometry([[0.,16.]])
        self.assertGreater(score['cost'],0.)
        self.assertGreater(score['hypotheses'][0]['observed_forecast_max_speed_mps'],40.)
        self.assertEqual(score['hypotheses'][0]['complete_forecast_horizon_s'],.2)

    def test_thin_obstacle_between_coarse_spatial_knots_is_included(self):
        tiny=track(x=0.,y=5.123,extent=[.001,.001])
        score=CompleteCorridorPreference(field(tiny),(.01,.01),spacing=10.).score_geometry([[0.,10.]])
        self.assertGreater(score['cost'],0.)
        self.assertLessEqual(score['min_enclosing_sat_gap_m'],0.)

    def test_moving_sources_remain_soft_but_have_less_untimed_weight(self):
        still=track('rsu',corroborated_stationary=True)
        moving=track('rsu',xy=[[i*2.,12.] for i in range(11)])
        scorer=CompleteCorridorPreference(field(still,moving),self.extent)
        score=scorer.score_geometry([[0.,20.]])
        stationary,dynamic=score['hypotheses']
        self.assertGreater(stationary['motion_weight'],dynamic['motion_weight'])
        self.assertGreater(dynamic['weighted_load'],0.)
        self.assertFalse(score['hard_veto'])

    def test_unconfirmed_and_low_confidence_boxes_are_never_dropped(self):
        value=track('ego',hits=0,confidence=0.,corroborated_stationary=False)
        score=CompleteCorridorPreference(field(value),self.extent).score_geometry([[0.,20.]])
        self.assertEqual(len(score['hypotheses']),1)
        self.assertGreater(score['hypotheses'][0]['weighted_load'],0.)

    def test_same_geometry_speed_profiles_share_one_cached_evaluation(self):
        scorer=CompleteCorridorPreference(field(track()),self.extent)
        first=scorer.score(path([[0.,20.]],speed=1.))
        second=scorer.score(path([[0.,20.]],speed=8.))
        self.assertEqual(first,second)
        self.assertEqual(scorer.evaluations,1)
        self.assertEqual(scorer.cache_hits,1)

    def test_field_snapshot_is_not_changed_by_later_caller_mutation(self):
        original=track()
        scorer=CompleteCorridorPreference(field(original),self.extent)
        original['xy']=[[100.,100.]]*11
        score=scorer.score_geometry([[0.,20.]])
        self.assertGreater(score['cost'],0.)

    def test_resolution_refinement_reduces_declared_enclosure_error(self):
        points=[[0.,.2],[.2,1.],[1.,2.],[1.5,4.]]
        obstacle=track(x=5.,y=4.)
        coarse=CompleteCorridorPreference(field(obstacle),self.extent,spacing=.4).score_geometry(points)
        fine=CompleteCorridorPreference(field(obstacle),self.extent,spacing=.05).score_geometry(points)
        self.assertLess(fine['hypotheses'][0]['enclosure_radius_upper_bound_m'],
                        coarse['hypotheses'][0]['enclosure_radius_upper_bound_m'])
        self.assertGreater(fine['station_cells'],coarse['station_cells'])

    def test_gaussian_tail_does_not_change_the_physical_corridor_penalty(self):
        first=track();second=track(sigma=[100.]*11)
        a=CompleteCorridorPreference(field(first),self.extent).score_geometry([[0.,20.]])
        b=CompleteCorridorPreference(field(second),self.extent).score_geometry([[0.,20.]])
        self.assertEqual(a['cost'],b['cost'])
        self.assertFalse(a['gaussian_sigma_used'])

    def test_invalid_geometry_or_source_is_rejected_without_fabricated_preference(self):
        for value in ([[0.,float('nan')]],[[0.,0.]],[]):
            with self.assertRaises(ValueError):
                CompleteCorridorPreference(field(track()),self.extent).score_geometry(value)
        with self.assertRaises(ValueError):
            CompleteCorridorPreference(field(track('ground_truth')),self.extent)
        with self.assertRaises(ValueError):
            CompleteCorridorPreference(field(track()),self.extent,spacing=0.)


if __name__=='__main__':
    unittest.main()
