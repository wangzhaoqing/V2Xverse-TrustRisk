"""P21 fixed public lane/section topology and the archived P20 R3 counterexample."""
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

import progressive_audit as audit
from variants.progressive_l2.l2_field.route_corridor import RouteCorridor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'simulation/leaderboard'))


def road(identifier, geometry='<line/>', elevation=0, marking='broken'):
    lanes = ''.join(
        '<lane id="%d" type="driving"><width sOffset="0" a="3.5"/>'
        '<roadMark sOffset="0" type="%s" laneChange="both"/></lane>' % (lane_id, marking)
        for lane_id in (-1, -2, -3))
    return ('<road id="%d" length="100" junction="9"><planView><geometry s="0" x="0" y="0" '
            'hdg="0" length="100">%s</geometry></planView><elevationProfile><elevation s="0" '
            'a="%s"/></elevationProfile><lanes><laneSection s="0"><right>%s</right></laneSection>'
            '</lanes></road>') % (identifier, geometry, elevation, lanes)


def fixture(roads, points):
    xml = ('<OpenDRIVE>'+roads+'</OpenDRIVE>').encode()
    route = dict(accepted=True, map_sha256=hashlib.sha256(xml).hexdigest(), route=points)
    return RouteCorridor(json.dumps(route).encode(), xml)


class FixedCorridorTests(unittest.TestCase):
    def test_fixed_anchor_one_hop_junction_union_and_deck(self):
        c = fixture(road(1)+road(2)+road(3, elevation=8), [[1, 8.75, 0], [90, 8.75, 0]])
        self.assertEqual(c.allowed, {(1, 0, -2), (1, 0, -3), (2, 0, -2), (2, 0, -3)})
        self.assertEqual(c.covered([[5, 1.75], [5, 3.5], [5, 8.75]], 0).tolist(), [False, True, True])
        self.assertFalse(c.covered([[5, 5.25]], 8)[0])
        self.assertFalse(c.covered([[105, 5.25]], 0)[0])
        self.assertEqual(c.context['topology']['terminal_points'], 0)
        self.assertEqual(c.context['source']['terminal_support_sha256'], None)

    def test_only_sections_with_fixed_route_anchors_authorize_bodies(self):
        single = road(1)
        begin = single.index('<laneSection s="0">')
        end = single.index('</laneSection>') + len('</laneSection>')
        sections = single[begin:end] + single[begin:end].replace('<laneSection s="0">', '<laneSection s="50">')
        c = fixture(single[:begin]+sections+single[end:], [[1, 8.75, 0], [40, 8.75, 0]])
        self.assertTrue(c.covered([[49.9, 5.25]], 0)[0])
        self.assertFalse(c.covered([[50.1, 5.25]], 0)[0])

    def test_shared_boundary_marking_and_both_signed_arcs(self):
        for k in (.02, -.02):
            def point(s, t):
                angle = k*s
                return [math.sin(angle)/k-t*math.sin(angle), -(1-math.cos(angle))/k-t*math.cos(angle)]
            anchors = [point(s, -8.75)+[0] for s in (1, 30)]
            piece = road(1, '<arc curvature="%s"/>' % k)
            permitted = fixture(piece, anchors)
            values = [point(10, t) for t in (-10.51, -10.5, -5.25, -3.5, -3.49)]
            self.assertEqual(permitted.covered(values, 0).tolist(), [False, True, True, True, False])
            blocked = fixture(piece.replace('type="broken"', 'type="solid"'), anchors)
            self.assertEqual(blocked.allowed, {(1, 0, -3)})
            with self.assertRaises(ValueError):
                fixture(piece, list(reversed(anchors)))

    def test_map_binding_and_unsupported_plan_geometry_fail_closed(self):
        xml = ('<OpenDRIVE>'+road(1)+'</OpenDRIVE>').encode()
        for accepted, sha in ((False, hashlib.sha256(xml).hexdigest()), (True, 'wrong')):
            with self.assertRaises(ValueError):
                RouteCorridor(json.dumps(dict(accepted=accepted, map_sha256=sha, route=[])).encode(), xml)
        with self.assertRaises(ValueError):
            fixture(road(1, '<spiral/>'), [[1, 8.75, 0], [90, 8.75, 0]])

    def test_archived_p20_selected_action_and_complete_independent_grids(self):
        run = ROOT/'results/progressive_l2_20261117/trials/p20/R3A_F01/C0/run'
        if not (run/'field_frames.jsonl').is_file():
            self.skipTest('Archived P20 R3 run unavailable')
        import carla
        from team_code.trustrisk.multilevel_decision import MultiLevelDecisionManager
        from variants.progressive_l2.l2_field.contact import _model

        route, xml = run/'navigation_route.json', run/'Town05_geometry.xodr'
        c = RouteCorridor.from_files(route, xml)
        independent = audit._AuditRouteCorridor(json.loads(route.read_text()), xml.read_text())
        topology = audit._corridor_topology(c.context['topology'], independent)
        self.assertEqual(topology['allowed_lane_keys'], [[12, 0, -3], [12, 0, -2], [34, 0, -3], [34, 0, -2]])
        # First failing body index for the physical 2s and first-hold bank.
        expected = {188: (None, None), 192: (183, None), 232: (31, 40), 236: (10, 10)}
        seen = set()
        with (run/'field_frames.jsonl').open() as source:
            for line in source:
                row = json.loads(line)
                step = row['step']
                if step not in expected:
                    continue
                record = row['candidates'][row['selected_candidate_index']]
                prefix, surface = record['execution_prefix'], record['driving_surface']
                own = prefix['own_state']
                pose = own['actor_transform']
                transform = carla.Transform(carla.Location(x=pose['x'], y=pose['y'], z=pose['z']),
                    carla.Rotation(yaw=pose['yaw'], pitch=pose['pitch'], roll=pose['roll']))
                actor = SimpleNamespace(id=own['actor_id'], get_transform=lambda: transform)
                manager = SimpleNamespace(_current_timestamp=row['now'], _ego_extent=lambda: row['physical_ego_extent'],
                    _local_to_world=lambda p, tr: MultiLevelDecisionManager._local_to_world(None, p, tr))
                proof = c.certify(manager, actor, surface, prefix)
                self.assertNotIn('detail', proof)
                self.assertEqual(proof['ok'], step == 188)
                generators = [audit._corridor_physical_queries(row, record, pose, _model),
                              audit._corridor_prefix_queries(row, prefix)]
                for name, generator, failed, planned in zip(('physical', 'prefix'), generators,
                                                           expected[step], (surface['physical']['poses_planned'], 41)):
                    sampler = proof[name]
                    self.assertEqual(None if sampler['ok'] else sampler['failure']['pose_index'], failed)
                    if failed is not None:
                        self.assertEqual(sampler['failure']['membership']['driving_lane_keys_on_route_roads'], [[34, 0, -1]])
                    rebuilt = audit._corridor_coverage(generator, independent, pose['z'])
                    audit._rebuild_corridor_sampler(sampler, rebuilt, planned, sampler['input'])
                seen.add(step)
                if seen == set(expected):
                    break
        self.assertEqual(seen, set(expected))


if __name__ == '__main__':
    unittest.main()
