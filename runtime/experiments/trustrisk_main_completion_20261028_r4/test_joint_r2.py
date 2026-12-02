import copy,json,math,sys,tempfile,types,unittest,subprocess
from pathlib import Path
from suite_io import read,sha,write
HERE=Path(__file__).resolve().parent


class JointRevisionTests(unittest.TestCase):
    def test_map_review_imports_in_a_cold_process_without_leaked_runtime_paths(self):
        code="import sys;sys.path.insert(0,"+repr(str(HERE))+");from map_support import geometry,crossing;geometry();assert crossing(dict(x=-190.,y=101.,z=.055450439453125))['accepted']"
        with tempfile.TemporaryDirectory() as td:
            result=subprocess.run([sys.executable,'-c',code],cwd=td,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            self.assertEqual(result.returncode,0,result.stdout.decode(errors='replace'))

    def test_real_query_gaps_have_exact_map_support_without_boundary_padding(self):
        from map_support import target,shoulder
        witnesses=read(HERE/'QUERY_SEAM_WITNESSES.json')
        c=read(HERE/'revised_bank/RTV_J01_A.json')
        for row in witnesses['RTV']:
            raw=copy.deepcopy(row['roles']['target']);proof=target(c,raw)
            self.assertTrue(proof['accepted']);self.assertTrue(proof['certificates'])
            self.assertEqual(raw,row['roles']['target'])
            self.assertTrue(all(x['proof']['boundary_padding_m']==0 for x in proof['certificates']))
        for row in witnesses['GHO']['samples']:self.assertTrue(shoulder(row['point'])['accepted'])
        self.assertTrue(any(r['lane_type'] is None for r in witnesses['GHO']['samples']))

    def test_map_certificates_reject_outside_and_wrong_height(self):
        from map_support import crossing,shoulder
        self.assertFalse(crossing(dict(x=0.,y=0.,z=0.))['accepted'])
        self.assertFalse(crossing(dict(x=-190.,y=101.,z=1.))['accepted'])
        self.assertFalse(shoulder(dict(x=0.,y=0.,z=0.))['accepted'])
        p=dict(read(HERE/'QUERY_SEAM_WITNESSES.json')['GHO']['samples'][0]['point']);p['z']=2.
        self.assertFalse(shoulder(p)['accepted'])

    def test_rtv_reuse_requires_identical_physical_and_reference_controls(self):
        from reuse_physical import equivalent
        for index in [1,2]:
            old=read(HERE/'candidate_bank'/('RTV_H0'+str(index)+'_B.json'))
            revised=read(HERE/'revised_bank'/('RTV_J0'+str(index)+'_A.json'))
            self.assertTrue(equivalent(old,revised))
            revised['target_speed_mps']+=.1;self.assertFalse(equivalent(old,revised))

    def test_revision_does_not_weaken_reference_hold_rule_or_risk_allocation(self):
        from risk_rules import classify
        for entry in read(HERE/'CANDIDATE_BANK.json'):
            c=read(HERE/entry['file']);source=next(r for r in read(HERE/'CANDIDATE_BANK_PARENT.json') if r['slot']==entry['slot'] and r['variant']==entry['variant'])
            old=read(HERE/source['file']);self.assertEqual(c.get('reference_hold_ego_s'),old.get('reference_hold_ego_s'))
            self.assertIsNone(c['calibrated_level']);self.assertIsNone(c['requested_level'])
        hit=dict(execution_complete=True,prefix_verified=True,risk_outcome='TARGET_CONTACT_WITH_DELAYED_REFERENCE')
        self.assertIsNone(classify(True,[hit]*2)['label']);self.assertIsNone(classify(False,[hit]*3)['label'])

    def test_ivis_add_native_approach_and_initial_target_outside_conflict_center(self):
        for index in [1,2,3]:
            c=read(HERE/'revised_bank'/('IVI_J0'+str(index)+'_A.json'))
            self.assertEqual(c['construction_prefix_m'],10.)
            self.assertAlmostEqual(c['conflict_target_s'],4.2+.1*(index-1))
            self.assertGreater(c['conflict_ego_s']-c['target_release_ego_s'],15.)
            self.assertNotIn('reference_hold_ego_s',c)

    def test_native_prefix_preserves_original_conflict_and_all_turn_coordinates(self):
        from materialize_bank import prefix
        class Waypoint:
            def __init__(self,x):
                self.transform=types.SimpleNamespace(location=types.SimpleNamespace(x=x,y=0.,z=0.),rotation=types.SimpleNamespace(yaw=0.))
                self.road_id=1;self.lane_id=-1;self.section_id=0;self.s=x;self.is_junction=False;self.lane_type='Driving'
            def previous(self,d):return [Waypoint(self.s-d)]
        world=types.SimpleNamespace(get_map=lambda:types.SimpleNamespace(get_waypoint=lambda *a,**k:Waypoint(0.)))
        carla=types.SimpleNamespace(Location=lambda **k:k,LaneType=types.SimpleNamespace(Driving=1))
        old=[dict(x=float(i),y=0.,z=0.,yaw=0.) for i in range(21)]
        case=dict(ego_path=old,ego_route=[old[0],old[-1]],conflict_ego_s=15.,post_turn_gate_ego_s=20.,target_release_ego_s=10.)
        c=prefix(world,carla,case,10.);self.assertEqual(c['ego_path'][-len(old):],old)
        self.assertEqual(c['conflict_ego_s'],25.);self.assertEqual(c['target_release_ego_s'],20.)
        self.assertEqual(c['ego_path'][0]['x'],-10.);self.assertEqual(c['prefix_construction']['actors_spawned'],0)
        self.assertEqual(case['ego_path'],old)

    def test_measured_ult_alignment_changes_actual_latched_release_without_method_scores(self):
        entries=[r for r in read(HERE/'CANDIDATE_BANK.json') if r['family']=='ULT']
        self.assertEqual(len(entries),6)
        for entry in entries:
            c=read(HERE/entry['file']);old=read(HERE/'candidate_bank'/(c['candidate_id'].replace('_J','_H')+'.json'))
            self.assertLess(c['target_release_ego_s'],old['target_release_ego_s']-5.)
            self.assertEqual(c['ego_path'],old['ego_path']);self.assertEqual(c['target_path'],old['target_path'])
        self.assertTrue(all(r['method_scores_used'] is False for r in read(HERE/'MEASURED_BANK_DERIVATION.json')))

    def test_native_prefix_measures_lane_arc_instead_of_reference_station(self):
        from materialize_bank import prefix
        class Waypoint:
            def __init__(self,s):
                self.transform=types.SimpleNamespace(location=types.SimpleNamespace(x=s*1.04,y=0.,z=0.),rotation=types.SimpleNamespace(yaw=0.))
                self.road_id=1;self.lane_id=-1;self.section_id=0;self.s=s;self.is_junction=False;self.lane_type='Driving'
            def previous(self,d):return [Waypoint(self.s-d)]
        world=types.SimpleNamespace(get_map=lambda:types.SimpleNamespace(get_waypoint=lambda *a,**k:Waypoint(0.)))
        carla=types.SimpleNamespace(Location=lambda **k:k,LaneType=types.SimpleNamespace(Driving=1))
        path=[dict(x=float(i),y=0.,z=0.,yaw=0.) for i in range(21)]
        case=dict(ego_path=path,ego_route=[path[0],path[-1]],conflict_ego_s=15.,post_turn_gate_ego_s=20.,target_release_ego_s=10.)
        actual=prefix(world,carla,case,10.)
        self.assertAlmostEqual(actual['prefix_construction']['measured_arc_m'],10.4)
        self.assertAlmostEqual(actual['conflict_ego_s'],25.4)

    def test_cut_gap_is_increased_and_full_merge_retained(self):
        sys.path.insert(0,str(HERE/'methods'));from motion import lengths
        for entry in read(HERE/'CANDIDATE_BANK.json'):
            if entry['family']!='CUT':continue
            c=read(HERE/entry['file']);old=read(HERE/'candidate_bank'/(c['candidate_id'].replace('_J','_H')+'.json'))
            self.assertGreater(lengths(c['ego_path'])[-1],lengths(old['ego_path'])[-1]+.5)
            self.assertEqual(c['target_path'],old['target_path']);self.assertEqual(c['cut']['nominal_approach_m'],old['cut']['nominal_approach_m'])
        sys.path.pop(0)

if __name__=='__main__':unittest.main()
