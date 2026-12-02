"""Reject missing, stale or tampered evidence for a real hold-exit decision."""
import copy
import unittest

import numpy as np

from field_analysis import corridor_evidence, corridor_confirmation, selected_pool_field
from l2_field.corridor import stationary_group, outside_candidate_corridor
from l2_field.field import OccupancyField
from l2_field.test_corridor import tracks


class EvidenceTests(unittest.TestCase):
    def test_selected_continuation_must_match_exact_display_field(self):
        frame=dict(step=8,gate='selected',origin='active_continuation',tracks=[dict(xy=[[0.,1.]])])
        pool=[dict(step=8,tracks=copy.deepcopy(frame['tracks']))]
        self.assertTrue(selected_pool_field([frame],pool))
        pool[0]['tracks'][0]['xy'][0][1]=2.
        self.assertFalse(selected_pool_field([frame],pool))
        self.assertFalse(selected_pool_field([frame],[]))

    def record(self):
        observed=tracks(2.5)
        route=np.column_stack((np.zeros(20),np.linspace(.8,18.,20)))
        group=stationary_group(OccupancyField(observed,.2),3)
        proof=outside_candidate_corridor(group,route,(2.45,1.06),-.45)
        proof.update(reference_xy=route.tolist(),ego_extent=[2.45,1.06],actor_id=3,
                     ready=True,confirmed=3,speed_limit=1.)
        candidate=dict(gate='accepted',path='field_offset_-0.45+cap_1.00',xy=[[0.,.1],[0.,.2]],
                       native_admissible=True,execution_bounds_ok=True,road=dict(ok=True),
                       spatial_check=dict(ok=True,full_static_clearance_m=.6,full_potential_peak=.4))
        return dict(hold_recovery=proof,tracks=observed,dt=.2,shift=-.45,speed=1.,
                    contributors=2,stamps=dict(ego=0.,rsu=0.),now=0.,
                    candidates=[candidate],final=candidate['path'],xy=candidate['xy'])

    def test_reproduce_geometry_and_reject_tampered_margin(self):
        record=self.record()
        self.assertTrue(corridor_evidence(record))
        record['hold_recovery']['lateral_margin_m']+=.1
        self.assertFalse(corridor_evidence(record))

    def test_reject_incomplete_source_clock_clearance_and_confirmation(self):
        for change in ('source','clock','clearance','confirmation'):
            record=copy.deepcopy(self.record())
            if change=='source':record['tracks'].pop()
            if change=='clock':record['stamps']['rsu']=-.5
            if change=='clearance':record['candidates'][0]['spatial_check']['full_static_clearance_m']=.49
            if change=='confirmation':record['hold_recovery']['confirmed']=2
            self.assertFalse(corridor_evidence(record),change)

    def test_confirmation_allows_replanned_curve_but_rejects_gap_and_lane_change(self):
        frames=[]
        for i in range(3):
            row=self.record();proof=row['hold_recovery'];candidate=row['candidates'][0]
            candidate['path']='field_curve_d'+str(i)
            proof.update(candidate_path=candidate['path'],lane_key=[34,0,-1],ready=i==2,confirmed=i+1)
            row['now']=i*.2;frames.append(row)
        self.assertTrue(corridor_confirmation(frames))
        frames[-1]['now']=.8
        self.assertFalse(corridor_confirmation(frames))
        frames[-1]['now']=.4;frames[-1]['hold_recovery']['lane_key']=[34,0,-2]
        self.assertFalse(corridor_confirmation(frames))


if __name__=='__main__':
    unittest.main()
