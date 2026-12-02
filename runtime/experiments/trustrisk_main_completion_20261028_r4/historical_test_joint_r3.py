import copy
import importlib.util
import math
import sys
import tempfile
import types
import unittest
from unittest import mock
from pathlib import Path
from suite_io import read,write,sha,files,verify

HERE=Path(__file__).resolve().parent

class RemainingCompletionTests(unittest.TestCase):
    def test_only_missing_slots_have_fixed_alternatives(self):
        pending=read(HERE/'PENDING_BANK.json');sealed=read(HERE/'SEALED_BANK.json')
        self.assertEqual(len(pending),14);self.assertEqual(len(sealed),4)
        expected={'ULT_Q12','ULT_Q13','IVI_Q11','IVI_Q12','IVI_Q13','RTV_Q11','RTV_Q12'}
        self.assertEqual({r['slot'] for r in pending},expected)
        self.assertFalse({r['slot'] for r in pending}&{r['slot'] for r in sealed})
        for slot in expected:self.assertEqual({r['variant'] for r in pending if r['slot']==slot},{'A','B'})
        self.assertEqual(read(HERE/'R3_SCOPE.json')['maximum_new_qualification_cells'],14*11+7)

    def test_no_collision_or_information_gate_thresholds_changed(self):
        scope=read(HERE/'R3_SCOPE.json')
        self.assertFalse(scope['risk_threshold_changed']);self.assertFalse(scope['gate_policy_changed'])
        for name,h in read(HERE/'PARENT_POLICY_CORE.json')['modules'].items():self.assertEqual(sha(HERE/'methods'/name),h)
        self.assertEqual(sha(HERE/'reference_runtime/information_gate.py'),read(HERE/'R3_REFERENCE_INVARIANTS.json')['information_gate.py'])
        self.assertEqual(sha(HERE/'reference_runtime/opportunity_audit.py'),read(HERE/'R3_REFERENCE_INVARIANTS.json')['opportunity_audit.py'])
        self.assertEqual(sha(HERE/'reference_runtime/qualification.py'),read(HERE/'R3_REFERENCE_INVARIANTS.json')['qualification.py'])

    def test_new_cases_have_distinct_executable_release_and_complete_paths(self):
        seen=set()
        for entry in read(HERE/'PENDING_BANK.json'):
            case=read(HERE/entry['file']);self.assertEqual(sha(HERE/entry['file']),entry['sha256'])
            self.assertIsNone(case['requested_level']);self.assertIsNone(case['calibrated_level'])
            source=read(HERE/'r3_sources'/(case['family']+'_J'+case['candidate_id'].split('_')[1][1:]+'_A.json'))
            self.assertEqual(case['ego_path'],source['ego_path']);self.assertEqual(case['target_path'],source['target_path'])
            self.assertEqual(case.get('reference_hold_ego_s'),source.get('reference_hold_ego_s'))
            self.assertEqual(case['initial_velocity_setup']['apply_after_settling_tick'],40)
            identity=(case['family'],case['target_release_ego_s'],case['initial_velocity_setup']['ego_mps'])
            self.assertNotIn(identity,seen);seen.add(identity)
            if case['family']=='IVI':
                self.assertNotIn('construction_prefix_m',case)
                self.assertGreaterEqual(case['prefix_construction']['measured_arc_m'],10.)
                self.assertGreater(case['conflict_ego_s']-case['target_release_ego_s'],24.)
            if case['family']=='RTV':self.assertGreaterEqual(case['conflict_ego_s']-case['target_release_ego_s'],15.)
            if case['family']=='ULT':self.assertEqual(case['initial_velocity_setup']['ego_mps'],7.)

    def test_materialization_never_rebuilds_prefix_and_rejects_changed_seal(self):
        from materialize_pending import materialize
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);entries=materialize(None,None,out)
            self.assertEqual(len(entries),18)
            self.assertEqual(entries,materialize(None,None,out))
            target=out/entries[0]['file'];target.write_bytes(target.read_bytes()+b' ')
            with self.assertRaises(ValueError):materialize(None,None,out)

    def test_native_tail_requires_unique_same_lane_forward_continuation(self):
        from reference_tail import extend
        class Waypoint:
            def __init__(self,x):
                self.transform=types.SimpleNamespace(location=types.SimpleNamespace(x=x,y=0.,z=0.),rotation=types.SimpleNamespace(yaw=0.))
                self.road_id=34;self.lane_id=-3;self.section_id=0;self.s=x;self.is_junction=False;self.lane_type='Driving'
            def next(self,d):return [Waypoint(self.s+d)]
        world=types.SimpleNamespace(get_map=lambda:types.SimpleNamespace(get_waypoint=lambda *a,**k:Waypoint(100.)))
        carla=types.SimpleNamespace(Location=lambda **k:k,LaneType=types.SimpleNamespace(Driving=1))
        case=dict(ego_path=[dict(x=float(i),y=0.,z=0.,yaw=0.) for i in range(101)])
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            for i in range(3):
                f=out/'heldout_physical'/('GHO_LAYOUT_01_reference_r'+str(i));f.mkdir(parents=True)
                (f/'PHY_scene.jsonl').write_text('{"ego_s":75.0}\n',encoding='utf8')
            new=extend(world,carla,case,out)
            self.assertEqual(case['ego_path'],new['ego_path']);self.assertNotIn('reference_tracking_tail',case)
            self.assertEqual(new['reference_tracking_tail']['measured_arc_m'],4.)
            self.assertFalse(new['reference_tracking_tail']['native_scoring_changed'])
            self.assertEqual(new,extend(None,None,case,out))
            (out/'heldout_physical/GHO_LAYOUT_01_reference_r0/PHY_scene.jsonl').write_text('{"ego_s":95.0}\n',encoding='utf8')
            with self.assertRaises(ValueError):extend(None,None,case,out)
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(Waypoint,'next',return_value=[]):
                with self.assertRaises(ValueError):extend(world,carla,case,Path(td))

    def test_reference_endpoint_repair_is_case_specific_and_cannot_modify_method_navigation(self):
        spec=importlib.util.spec_from_file_location('tested_tail_driver',HERE/'reference_runtime/witness_driver.py')
        sys.path.insert(0,str(HERE/'reference_runtime'))
        try:
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            case=read(HERE/'methods/cases/GHO_Q05.json');original=module.Driver(case,dict(mode='REFERENCE'))
            modified=copy.deepcopy(case);last=case['ego_path'][-1];yaw=math.radians(last['yaw'])
            points=[dict(x=last['x']+i*math.cos(yaw),y=last['y']+i*math.sin(yaw),z=last['z'],yaw=last['yaw']) for i in range(1,5)]
            modified['reference_tracking_tail']=dict(original_path=copy.deepcopy(case['ego_path']),points=points,reference_only=True,native_scoring_changed=False)
            changed=module.Driver(modified,dict(mode='REFERENCE'))
            self.assertGreater(changed.follower.arc[-1],original.follower.arc[-1]+3.9)
            self.assertEqual(original.projector.path,changed.projector.path)
            modified['reference_tracking_tail']['native_scoring_changed']=True
            with self.assertRaises(ValueError):module.Driver(modified,dict(mode='REFERENCE'))
        finally:sys.path.pop(0)
        self.assertNotIn('reference_tracking_tail',(HERE/'methods/navigation_control.py').read_text(encoding='utf8'))

    def test_rerun_bound_and_sealed_recovery_no_launcher(self):
        code=(HERE/'run_complete.py').read_text(encoding='utf8')
        self.assertIn("len(state['attempts'])>=161",code)
        self.assertNotIn('import_physical(previous',code)
        self.assertNotIn("'--scope','recovery'",code)
        parent=read(HERE/'MAIN_PARENT.json')
        self.assertEqual(parent['heldout_physical_reused'],8);self.assertEqual(parent['recovery_reused'],90)

if __name__=='__main__':unittest.main()
