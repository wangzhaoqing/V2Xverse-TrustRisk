import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

import observed_surface as audit


class ObservedSurfaceTests(unittest.TestCase):
    def make_run(self,root):
        root=Path(root);(root/'l2_field').mkdir()
        files=['l2_field/execution_prefix.py','l2_field/prefix_contact.py','l2_field/bypass.py']
        identity={}
        for name in files:
            (root/name).write_text('# fixture\n')
            identity[name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
        (root/'development_identity.json').write_text(json.dumps(dict(sha256=identity)))
        body=dict(x=0.,y=0.,ex=1.,ey=.5,yaw=0.,transform=dict(z=.1))
        (root/'M2_C0_scene.jsonl').write_text(json.dumps(dict(frame=11,t=.55,ego=body))+'\n')
        (root/'Town05_geometry.xodr').write_text('fixture only')
        return root,body

    def test_boundary_and_interior_samples_catch_corner_blind_side_point(self):
        body=dict(x=0.,y=0.,ex=1.,ey=.5,yaw=0.)
        points=audit.body_points(body)
        self.assertTrue(np.any(np.all(np.isclose(points,[0.,.5]),axis=1)))
        self.assertTrue(np.any(np.all(np.isclose(points,[.3,.2]),axis=1)))
        self.assertTrue(all(abs(x)<=1. and abs(y)<=.5 for x,y in points))
        self.assertEqual(len(points),len(set(map(tuple,points))))

    def test_complete_audit_records_side_failure_even_when_corners_and_center_are_clear(self):
        with tempfile.TemporaryDirectory() as directory:
            root,body=self.make_run(directory)
            manager=SimpleNamespace(_lane_type_is_driving=lambda wp:True)
            counter=SimpleNamespace(calls=0)
            class Map:
                def get_waypoint(self,location,project_to_road=False):
                    counter.calls+=1
                    if abs(location.x)<.01 and location.y>.49:return None
                    return SimpleNamespace(transform=SimpleNamespace(location=SimpleNamespace(z=0.)))
            road=Map()
            for x,y in ((-1.,-.5),(-1.,.5),(1.,-.5),(1.,.5),(0.,0.)):
                self.assertFalse(abs(x)<.01 and y>.49)
            with mock.patch.object(audit,'_resolver',return_value=(manager,road,counter)):
                result=audit.audit_observed_surface(root,road)
            self.assertTrue(result['complete']);self.assertFalse(result['ok'])
            self.assertEqual(result['invalid_frames'],1)
            self.assertEqual(result['invalid'][0]['frame'],11)
            self.assertGreater(result['points_checked'],5)
            self.assertEqual(result['actual_raw_map_queries'],result['resolver_calls'])

    def test_old_policy_absence_is_not_retroactive_full_body_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'development_identity.json').write_text(json.dumps(dict(sha256={})))
            self.assertIsNone(audit.audit_observed_surface(root,object()))

    def test_changed_or_incomplete_prefix_sources_fail_before_map_queries(self):
        with tempfile.TemporaryDirectory() as directory:
            root,_=self.make_run(directory)
            (root/'l2_field/execution_prefix.py').write_text('# changed\n')
            with self.assertRaisesRegex(ValueError,'Changed prefix source'):
                audit.audit_observed_surface(root,object())
            data=json.loads((root/'development_identity.json').read_text())
            del data['sha256']['l2_field/execution_prefix.py']
            (root/'development_identity.json').write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'Incomplete'):
                audit.audit_observed_surface(root,object())


if __name__=='__main__':unittest.main()
