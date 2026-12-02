import copy,importlib.util,json,math,sys,tempfile,types,unittest
from pathlib import Path
from unittest import mock
from suite_io import read,sha,write
HERE=Path(__file__).resolve().parent


class CompletionTests(unittest.TestCase):
    def test_joint_bank_is_finite_operatively_distinct_and_unlabelled(self):
        from build_candidates import bank
        generated=bank();entries=read(HERE/'CANDIDATE_BANK.json')
        self.assertEqual(len(generated),22);self.assertEqual(len({v['slot'] for v in entries}),11)
        seen=set()
        for item in entries:
            self.assertEqual(sha(HERE/item['file']),item['sha256']);c=read(HERE/item['file'])
            source=read(HERE/'methods/cases'/(item['slot']+'.json'))
            self.assertIsNone(c['calibrated_level']);self.assertIsNone(c['requested_level'])
            if c['family']!='CUT':self.assertEqual(c['ego_path'],source['ego_path'])
            else:self.assertGreater(len(c['target_path']),60)
            self.assertNotIn('online_contract',c)
            self.assertEqual(c['initial_velocity_setup']['apply_after_settling_tick'],40)
            self.assertGreater(c['conflict_ego_s'],0);self.assertGreater(c['post_turn_gate_ego_s'],c['conflict_ego_s'])
            fields=['ego_path','target_path','initial_velocity_setup','target_release_ego_s','target_speed_mps']
            identity=json.dumps({k:c[k] for k in fields},sort_keys=True)
            self.assertNotIn(identity,seen);seen.add(identity)
            if c['family']=='RTV':
                self.assertEqual(c['target_path'],source['target_path'])
                for point in c['ego_path']:
                    self.assertTrue({'road_id','lane_id','section_id','s'}<=set(point))
                    self.assertIn(point,source['ego_path'])

    def test_path_clipping_preserves_conflict_and_cut_verified_tail(self):
        sys.path.insert(0,str(HERE/'methods'));from motion import lengths,sample
        sys.path.insert(0,str(HERE/'risk_runtime'));from cut_reference import tail_anchor
        for e in read(HERE/'CANDIDATE_BANK.json'):
            c=read(HERE/e['file']);old=read(HERE/'methods/cases'/(e['slot']+'.json'))
            for role in ['ego','target']:
                a=sample(c[role+'_path'],lengths(c[role+'_path']),c['conflict_'+role+'_s'])
                b=sample(old[role+'_path'],lengths(old[role+'_path']),old['conflict_'+role+'_s'])
                self.assertLess(math.hypot(a['x']-b['x'],a['y']-b['y']),1e-5)
            if c['family']=='CUT':self.assertGreaterEqual(tail_anchor(c)['target_tail_m'],20.)
        sys.path.pop(0);sys.path.pop(0)

    def test_initial_velocity_once_only_before_trial_and_never_position_reset(self):
        spec=importlib.util.spec_from_file_location('tested_initial_encounter',HERE/'methods/initial_encounter.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        case=read(HERE/'candidate_bank/ULT_H01_A.json');calls=[]
        def actor(role,aid):return types.SimpleNamespace(type_id='vehicle.test',id=aid,set_target_velocity=lambda v:calls.append((role,v)))
        receipt=[];scene=types.SimpleNamespace(case=case,ticks=40,ego=actor('ego',1),target=actor('target',2),write=lambda n,v:receipt.append((n,v)))
        with mock.patch.dict(sys.modules,{'carla':types.SimpleNamespace(Vector3D=lambda **k:k)}):
            value=module.initialize(scene,types.SimpleNamespace(frame=100));self.assertEqual(len(calls),2)
            self.assertEqual(value['first_active_frame'],101);self.assertEqual(value['active_frame_velocity_resets'],0)
            with self.assertRaises(ValueError):module.initialize(scene,types.SimpleNamespace(frame=100))
            scene.ticks=41
            with self.assertRaises(ValueError):module.initialize(scene,types.SimpleNamespace(frame=101))
        scene.case={};self.assertIsNone(module.initialize(scene,None));self.assertEqual(len(calls),2)

    def test_initial_state_audit_rejects_missing_receipt_wrong_speed_or_boundary(self):
        spec=importlib.util.spec_from_file_location('tested_initial_audit',HERE/'methods/initial_state_review.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        case=read(HERE/'candidate_bank/ULT_H01_A.json');scene=[];records=[]
        for i,role in enumerate(['ego','target'],1):
            speed=case['initial_velocity_setup'][role+'_mps'];angle=math.radians(case[role+'_path'][0]['yaw']);velocity=dict(x=speed*math.cos(angle),y=speed*math.sin(angle),z=0.)
            records.append(dict(role=role,actor_id=i,requested_speed_mps=speed,velocity=velocity))
        for frame in range(1,42):
            row=dict(frame=frame,staging=frame<=40)
            for r in records:row[r['role']]=dict(id=r['actor_id'],speed=r['requested_speed_mps'],vx=r['velocity']['x'],vy=r['velocity']['y'])
            scene.append(row)
        receipt=dict(version='INITIAL_ENCOUNTER_STATE_V1',issued_at_last_settling_frame=40,first_active_frame=41,records=records,position_resets=0,active_frame_velocity_resets=0,continuous_velocity_override=False)
        self.assertTrue(module.audit(case,scene,receipt)['verified']);self.assertFalse(module.audit(case,scene,{})['verified'])
        wrong=copy.deepcopy(receipt);wrong['issued_at_last_settling_frame']=39;self.assertFalse(module.audit(case,scene,wrong)['verified'])
        scene[-1]['ego']['vx']=0.;scene[-1]['ego']['vy']=0.;self.assertFalse(module.audit(case,scene,receipt)['verified'])

    def test_primary_collision_partition_keeps_late_observations_without_scoring_them(self):
        from epoch_events import partition
        events=[dict(frame=10),dict(frame=11),dict(frame=12)]
        primary,late,unmatched=partition(events,10,{10})
        self.assertEqual(primary,[events[0]]);self.assertEqual(late,events[1:]);self.assertEqual(unmatched,[])
        self.assertEqual(partition(events,11,{10})[2],[11])

    def test_physical_staging_coast_and_delayed_reference_have_defined_controls(self):
        sys.path.insert(0,str(HERE/'risk_runtime'));import physics_policy as pp
        c=read(HERE/'candidate_bank/ULT_H01_A.json');row=dict(staging=True,ego_s=0.,frame=1,elapsed=0.)
        for mode in ['coast','reference','delayed']:
            speed,brake,rule,used,clock=pp.action(c,row,mode,None)
            self.assertTrue(brake);self.assertFalse(used);self.assertIsNone(clock)
        row['staging']=False
        with mock.patch.object(pp,'reference_action',return_value=(7.,True,'GT_WAIT_CLEAR')):
            self.assertFalse(pp.action(c,row,'coast',None)[1])
            self.assertTrue(pp.action(c,row,'reference',None)[1])
            _,brake,_,used,clock=pp.action(c,row,'delayed',None);self.assertFalse(brake);self.assertFalse(used)
            row['elapsed']=.4;self.assertTrue(pp.action(c,row,'delayed',clock)[1])
        sys.path.pop(0)

    def test_own_physical_replay_detects_control_tampering(self):
        sys.path.insert(0,str(HERE/'risk_runtime'));import physics_policy as pp
        from motion import Follower
        c=read(HERE/'candidate_bank/IVI_H01_A.json');driver=Follower(c['ego_path']);rows=[]
        for i in range(3):
            ego=dict(c['ego_path'][0],speed=0.);row=dict(frame=i+1,elapsed=i*.05,ego=ego,ego_s=0.,staging=i==0)
            speed,brake,rule,use,_=pp.action(c,row,'coast',None);command,_,_,_=driver.command(ego,speed,brake)
            row.update(issued_control=command,reference_rule=rule,delayed_reference_released=use);rows.append(row)
        self.assertEqual(pp.replay(c,rows,'coast'),[]);rows[-1]['issued_control']['brake']=.7
        self.assertEqual(pp.replay(c,rows,'coast'),[3]);sys.path.pop(0)

    def test_reference_approach_audit_and_no_anticipation_before_release(self):
        spec=importlib.util.spec_from_file_location('tested_approach',HERE/'methods/approach_review.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        case=read(HERE/'candidate_bank/IVI_H01_A.json');rows=[]
        for i in range(30):rows.append(dict(staging=False,frame=i+41,t=i*.05,target_motion_commanded=i==29,ego_s=i*.4,ego_error_m=0.,ego=dict(speed=8.5)))
        self.assertTrue(module.audit(case,rows)['verified'])
        rows[20]['ego']['speed']=0.;self.assertFalse(module.audit(case,rows)['verified'])
        self.assertFalse(module.audit(case,rows[20:])['verified'])
        sys.path.insert(0,str(HERE/'risk_runtime'));import physics_policy as pp
        row=dict(staging=False,ego_s=30.,frame=1,elapsed=0.,active=False)
        with mock.patch.object(pp,'reference_action',side_effect=AssertionError('Target not released')):
            self.assertFalse(pp.action(case,row,'reference',None)[1])
        sys.path.pop(0)

    def test_reserved_bank_fixed_order_curved_driving_corridor_and_exit_tail(self):
        from reserved_bank import layouts
        from opendrive_surface import Corridor
        from motion import lengths
        candidates=list(layouts());self.assertEqual([c['source_layout_details']['road_station'] for c in candidates],[150.,180.,210.])
        corridor=Corridor((HERE/'Town05_geometry.xodr').read_text())
        for c in candidates:
            self.assertGreater(lengths(c['ego_path'])[-1]-c['post_turn_gate_ego_s'],20.)
            self.assertTrue(all(corridor.locate(p['x'],p['y'],p['z']) for p in c['ego_path']))
        self.assertTrue(all(math.hypot(a['origin']['x']-b['origin']['x'],a['origin']['y']-b['origin']['y'])>30. for a,b in zip(candidates,candidates[1:])))

    def test_policies_unchanged_and_recovery90_is_reused_without_launcher(self):
        old=read(HERE/'PARENT_POLICY_CORE.json')['modules']
        for n in ['m1_baseline.py','M1_CONFIG.json','recovery_candidate.py','navigation_control.py','common_input.py','bridge_runtime.py','online_contract.py']:
            self.assertEqual(sha(HERE/'methods'/n),old[n])
        source=(HERE/'run_complete.py').read_text()
        self.assertNotIn("'--scope','recovery'",source);self.assertNotIn("'--reuse-formal'",source)
        self.assertEqual(read(HERE/'MAIN_PARENT.json')['recovery_reused'],90)

if __name__=='__main__':unittest.main()
