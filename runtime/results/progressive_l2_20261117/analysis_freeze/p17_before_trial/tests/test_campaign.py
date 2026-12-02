import unittest
from copy import deepcopy
from campaign_report import assess


class CampaignTests(unittest.TestCase):
    def test_exact_half_second_stop_counts(self):
        from campaign import stop_bouts
        stopped=dict(staging=False,ego=dict(speed=0.))
        moving=dict(staging=False,ego=dict(speed=1.))
        self.assertEqual(stop_bouts([stopped]*9+[moving]+[stopped]*10),[.5])

    def test_recovery_uses_its_frozen_route_contract(self):
        from run_cell import scene_preflight
        from unittest.mock import Mock
        surface=Mock(return_value=dict(applicable=True,accepted=False))
        case=dict(family='RTV',opendrive_sha256='map',recovery_schedule={})
        route=dict(accepted=True,case_sha256='case',map_sha256='map')
        result=scene_preflight(None,None,case,route,'case',surface)
        self.assertTrue(result['accepted'])
        surface.assert_not_called()
        for key,value in [('accepted',False),('case_sha256','wrong'),('map_sha256','wrong')]:
            with self.assertRaises(ValueError):
                scene_preflight(None,None,case,dict(route,**{key:value}),'case',surface)
        del case['recovery_schedule']
        with self.assertRaises(ValueError):
            scene_preflight(None,None,case,route,'case',surface)
        surface.assert_called_once()

    def test_early_collision_is_not_an_efficiency_win(self):
        base=dict(case='X',condition='C0',site_sha256='s',route_sha256='r',model_hashes=['m'],
                  safe_complete=True,evidence_ok=True,completed=True,collision_events=0,
                  overlap_frames=0,infractions={'collisions_vehicle':0},game_s=30.,min_active_body_gap_m=2.)
        failed=deepcopy(base)
        failed.update(safe_complete=False,completed=False,collision_events=1,game_s=4.)
        result=assess(base,failed)
        self.assertFalse(result['passed'])
        self.assertIsNone(result['saved_game_s'])
        self.assertFalse(assess(failed,deepcopy(failed))['passed'])
        faster=deepcopy(base);faster['game_s']=25.
        self.assertTrue(assess(base,faster)['passed'])
        faster['min_active_body_gap_m']=.2
        self.assertFalse(assess(base,faster)['passed'])
        faster['min_active_body_gap_m']=2.;faster['site_sha256']='different'
        self.assertFalse(assess(base,faster)['passed'])

    def test_prescribed_wait_must_not_be_lost(self):
        base=dict(case='R2A',condition='C0',site_sha256='s',route_sha256='r',model_hashes=['m'],
                  safe_complete=False,evidence_ok=True,completed=False,collision_events=0,
                  overlap_frames=0,infractions={'vehicle_blocked':1,'collisions_vehicle':0},game_s=60.,min_active_body_gap_m=2.,
                  recovery_task=dict(prescribed_task_completed=True,corridor_verified=True,
                                     dangerous_release_observed=False))
        base['prescribed_task_complete']=True
        candidate=deepcopy(base)
        self.assertTrue(assess(base,candidate)['passed'])
        candidate.update(safe_complete=True,completed=True,game_s=30.)
        candidate['recovery_task']['prescribed_task_completed']=False
        candidate['prescribed_task_complete']=False
        self.assertFalse(assess(base,candidate)['passed'])

    def test_initial_motion_followed_by_block_is_not_task_completion(self):
        from campaign import task_complete
        blocked=dict(evidence_ok=True,safe_complete=False,
                     recovery_task=dict(task='SAFE_PROGRESS',prescribed_task_completed=True))
        self.assertFalse(task_complete(blocked))
        blocked['recovery_task']['task']='SAFE_HOLD'
        self.assertTrue(task_complete(blocked))


if __name__=='__main__':unittest.main()
