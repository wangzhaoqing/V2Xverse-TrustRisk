import copy,json,math,sys,tempfile,types,unittest
from pathlib import Path
from suite_io import read,write,sha
HERE=Path(__file__).resolve().parent

def fake_world(raw=None,wrong_lane=False):
    from endpoint_anchor import exact_point
    class Waypoint:
        def __init__(self,station):
            p=exact_point(station);self.s=station;self.road_id=34;self.lane_id=-2 if wrong_lane else -3
            self.lane_type='Driving';self.is_junction=False;self.section_id=0
            self.transform=types.SimpleNamespace(location=types.SimpleNamespace(**{k:p[k] for k in ['x','y','z']}),rotation=types.SimpleNamespace(yaw=p['yaw']))
        def next(self,d):return [Waypoint(self.s+d)]
    calls=[]
    class Map:
        def get_waypoint(self,*args,**kw):
            calls.append(('raw',kw));assert kw['project_to_road'] is False
            return raw
        def get_waypoint_xodr(self,*args):
            calls.append(('xodr',args));return Waypoint(args[2])
    world=types.SimpleNamespace(get_map=lambda:Map())
    carla=types.SimpleNamespace(Location=lambda **kw:kw,LaneType=types.SimpleNamespace(Driving=1))
    return world,carla,calls

class LastTwoGapsTests(unittest.TestCase):
    def test_only_last_slot_has_two_distinct_unlabelled_operational_candidates(self):
        entries=read(HERE/'PENDING_BANK.json');self.assertEqual(len(entries),2)
        self.assertEqual({e['slot'] for e in entries},{'RTV_Q11'})
        source=read(HERE/'sealed_cases/RTV_K02_A.json');releases=[]
        for entry in entries:
            c=read(HERE/entry['file']);self.assertEqual(sha(HERE/entry['file']),entry['sha256'])
            self.assertEqual(c['ego_path'],source['ego_path']);self.assertEqual(c['target_path'],source['target_path'])
            self.assertEqual(c['initial_velocity_setup'],source['initial_velocity_setup'])
            self.assertIsNone(c['calibrated_level']);self.assertIsNone(c['requested_level'])
            self.assertEqual(c['source_case_sha256'],sha(HERE/'methods/cases/RTV_Q11.json'))
            self.assertAlmostEqual(abs(c['target_release_ego_s']-source['target_release_ego_s']),.4)
            releases.append(c['target_release_ego_s'])
        self.assertEqual(len(set(releases)),2)

    def test_all_ten_accepted_slots_are_pinned_and_not_candidates(self):
        sealed=read(HERE/'SEALED_BANK.json');binding=read(HERE/'MAIN_PARENT.json')
        self.assertEqual(len(sealed),10);self.assertEqual({e['slot'] for e in sealed},set(binding['accepted_slots']))
        self.assertEqual({e['family'] for e in sealed},{'ULT','IVI','CUT','RTV'})
        for e in sealed:self.assertEqual(e['sha256'],sha(HERE/e['file']))
        original_slots={r['candidate_id'] for r in read(HERE/'INSTANCE_REUSE_50.json')['records']}
        self.assertTrue(set(binding['accepted_slots'])<=original_slots)
        self.assertNotIn('IVI_Q13',binding['accepted_slots'])
        for row in read(HERE/'SLOT_BINDING_CORRECTION.json'):
            original=read(HERE/'original_slot_cases'/(row['candidate_id']+'.json'))
            corrected=read(HERE/'sealed_cases'/(row['candidate_id']+'.json'))
            self.assertEqual(corrected,dict(original,prospective_replaces=row['corrected_slot']))
            planned=next(e for e in read(HERE/'CANDIDATE_BANK.json') if e['candidate_id']==row['preexisting_plan_candidate'])
            self.assertEqual(planned['slot'],row['corrected_slot'])
        self.assertEqual(len(binding['route_ancestor']['pins']),84)
        self.assertFalse({e['slot'] for e in sealed}&{e['slot'] for e in read(HERE/'PENDING_BANK.json')})

    def test_exact_anchor_handles_raw_none_without_nearest_lane_or_actor_movement(self):
        from endpoint_anchor import locate,exact_point
        case=dict(ego_path=[exact_point(105.),exact_point(195.)],source_layout_details=dict(road=34,ego_lane=-3,road_station=150.,selection_rank=1))
        world,carla,calls=fake_world()
        with tempfile.TemporaryDirectory() as td:
            wp=locate(world,carla,case,Path(td));self.assertEqual((wp.road_id,wp.lane_id,wp.s),(34,-3,195.))
            report=read(Path(td)/'REFERENCE_ENDPOINT_ANCHOR.json')
            self.assertIsNone(report['raw_query']);self.assertFalse(report['nearest_lane_search']);self.assertFalse(report['actors_relocated'])
            self.assertEqual(calls[-1],('xodr',(34,-3,195.)))
            shifted=copy.deepcopy(case);shifted['ego_path'][-1]['x']+=.01
            with self.assertRaises(ValueError):locate(world,carla,shifted,Path(td))
        bad,carla,_=fake_world(wrong_lane=True)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):locate(bad,carla,case,Path(td))

    def test_materialize_reuses_native_prefix_and_rejects_changed_case_bytes(self):
        from materialize_pending import materialize
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);bank=materialize(None,None,out);self.assertEqual(len(bank),12)
            self.assertEqual(bank,materialize(None,None,out))
            self.assertEqual(read(out/'BANK_CONSTRUCTION.json')['pending'],2)
            self.assertEqual(read(out/'BANK_CONSTRUCTION.json')['sealed_replacements'],10)
            f=out/bank[0]['file'];f.write_bytes(f.read_bytes()+b' ')
            with self.assertRaises(ValueError):materialize(None,None,out)

    def test_tail_reuse_excludes_endpoint_braking_zone_and_construction_failure_is_aggregated(self):
        from endpoint_anchor import exact_point
        from reference_tail import extend,extend_or_record
        path=[exact_point(105.+i*.5) for i in range(181)]
        case=dict(ego_path=path,source_layout_details=dict(road=34,ego_lane=-3,road_station=150.,selection_rank=1))
        world,carla,_=fake_world()
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            for i in range(3):
                f=out/'heldout_physical'/('GHO_LAYOUT_01_reference_r'+str(i));f.mkdir(parents=True)
                (f/'PHY_scene.jsonl').write_text('{"ego_s":74.09}\n',encoding='utf8')
            result=extend(world,carla,case,out)
            self.assertEqual(result['ego_path'],case['ego_path']);self.assertNotIn('reference_tracking_tail',case)
            self.assertGreaterEqual(result['reference_tracking_tail']['measured_arc_m'],4.)
            (out/'heldout_physical/GHO_LAYOUT_01_reference_r0/PHY_scene.jsonl').write_text('{"ego_s":95.0}\n',encoding='utf8')
            state=dict(errors=[])
            self.assertIsNone(extend_or_record(world,carla,case,out,state))
            self.assertEqual(state['errors'][0]['key'],'reserved_endpoint_construction')
            self.assertTrue((out/'state.json').exists())

    def test_method_gate_and_native_score_versions_unchanged(self):
        for n,h in read(HERE/'PARENT_POLICY_CORE.json')['modules'].items():self.assertEqual(sha(HERE/'methods'/n),h)
        for n,h in read(HERE/'R3_REFERENCE_INVARIANTS.json').items():self.assertEqual(sha(HERE/'reference_runtime'/n),h)
        self.assertFalse(read(HERE/'R4_SCOPE.json')['method_retuning'])

    def test_execution_budget_does_not_drop_missing_route_publication_or_launch_recovery(self):
        s=(HERE/'run_complete.py').read_text(encoding='utf8')
        self.assertIn("len(state['attempts'])>=29",s);self.assertNotIn("'--scope','recovery'",s)
        self.assertIn("newcases=[out/v['case_file'] for v in state['main_replacements'].values()]",s)
        self.assertIn("read(existing).get('case_sha256')==sha(casefile)",s)
        self.assertIn('if c is not None:',s)
        self.assertEqual(read(HERE/'R4_SCOPE.json')['maximum_new_qualification_cells'],2*11+7)

if __name__=='__main__':unittest.main()
