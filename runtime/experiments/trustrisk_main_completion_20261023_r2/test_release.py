import copy,hashlib,importlib.util,json,sys,tempfile,unittest
from pathlib import Path
from suite_io import read,sha,write
from risk_rules import intervention,rows,classify,paired_prefix
from freeze_release import build
from run_matrix_v2 import validate
from case_contract import validate as validate_case
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('response_protocol',HERE/'risk_runtime/protocol.py');rp=importlib.util.module_from_spec(spec);spec.loader.exec_module(rp)

class Tests(unittest.TestCase):
    def test_complete_model_schema_for_existing_instances_and_reserved_layout(self):
        for item in read(HERE/'INSTANCE_REUSE_50.json')['records']:self.assertTrue(validate_case(read(HERE/'methods'/item['case_file'])))
        for item in read(HERE/'RECOVERY_30.json')['instances']:self.assertTrue(validate_case(read(HERE/item['case_file'])))
        new=read(HERE/'heldout_runtime/cases/GHO_LAYOUT_01.json');self.assertTrue(validate_case(new))
        new.pop('rsu_camera')
        with self.assertRaises(ValueError):validate_case(new)
    def test_three_repeats_and_baseline_are_required_for_labels(self):
        safe=dict(execution_complete=True,prefix_verified=True,risk_outcome='CLEAN_DELAYED_REFERENCE')
        hit=dict(safe,risk_outcome='TARGET_CONTACT_WITH_DELAYED_REFERENCE')
        self.assertEqual(classify(True,[safe]*3)['label'],'BOUNDARY')
        self.assertEqual(classify(True,[hit]*3)['label'],'HIGH')
        for base,probes in [(False,[hit]*3),(True,[safe]*2),(True,[safe,hit,safe]),(True,[dict(hit,prefix_verified=False)]*3),(True,[dict(hit,risk_outcome='UNRESOLVED_DELAYED_REFERENCE')]*3)]:
            self.assertIsNone(classify(base,probes)['label'])

    def test_target_control_cannot_enter_before_delay_release(self):
        self.assertEqual(rp.phase(True,40,1,.4),'RECORDED_PREFIX')
        self.assertEqual(rp.phase(False,.95,1,.4),'RECORDED_PREFIX')
        self.assertEqual(rp.phase(False,1.,1,.4),'COAST_DELAY')
        self.assertEqual(rp.phase(False,1.35,1,.4),'COAST_DELAY')
        self.assertEqual(rp.phase(False,1.4,1,.4),'GT_REFERENCE')

    def test_prefix_mismatch_is_detected_before_using_recorded_information_clock(self):
        r=dict(ego=dict(x=1,y=2,speed=3),target=dict(x=4,y=5,speed=1),elapsed=6.)
        self.assertTrue(rp.compare(r,r)['verified'])
        shifted=copy.deepcopy(r);shifted['target']['x']+=.3
        self.assertFalse(rp.compare(shifted,r)['verified'])

    def test_live_reference_and_coast_prefix_must_match(self):
        r=dict(staging=False,elapsed=.05,frame=1,ego=dict(x=0,y=0,speed=1),target=dict(x=2,y=0,speed=1))
        self.assertTrue(paired_prefix([r],[r],1)['verified'])
        q=copy.deepcopy(r);q['target']['x']+=1
        self.assertFalse(paired_prefix([r],[q],1)['verified'])
        shifted=copy.deepcopy(r);shifted['elapsed']+=.05
        self.assertFalse(rp.compare(shifted,r)['verified'])

    def test_all_34_sources_have_a_real_hazard_intervention_and_exact_case_hash(self):
        source=read(HERE/'RISK_SOURCES.json');self.assertEqual(len(source),34)
        for r in source:
            folder=HERE/r['source_dir'];case=read(folder/'site.json')
            self.assertEqual(sha(folder/'site.json'),r['case_sha256'])
            self.assertEqual(sha(folder/'B_PHY_C0_scene.jsonl'),r['scene_sha256'])
            clock=intervention(case,rows(folder/'B_PHY_C0_scene.jsonl'),rows(folder/'B_PHY_C0_applied_control.jsonl'))
            self.assertIsNotNone(clock);self.assertGreater(clock['elapsed'],0)
        self.assertEqual({r['family'] for r in source},{'GHO','ULT','IVI','CUT','RTV'})

    def test_four_cyclist_cases_are_matched_pairs_and_reference_targets_agree(self):
        changes=read(HERE/'RELEASE_PROTOCOL.json')['new_cyclist_recovery'];self.assertEqual(len(changes),4)
        for i in [4,5]:
            a=read(HERE/'methods/cases'/('R1A_F0'+str(i)+'.json'));b=read(HERE/'methods/cases'/('R1B_F0'+str(i)+'.json'))
            self.assertEqual(a['target_blueprint'],b['target_blueprint']);self.assertEqual(a['target_blueprint'],'vehicle.diamondback.century')
            self.assertEqual(a['ego_path'][0],b['ego_path'][0]);self.assertEqual(a['target_path'][0],b['target_path'][0])
            for c in [a,b]:
                self.assertEqual(c['target_blueprint'],c['physical_reference_case']['target_blueprint'])
                self.assertEqual(c['target_speed_mps'],c['physical_reference_case']['target_speed_mps'])

    def test_changed_recovery_cases_update_all_90_matrix_hashes(self):
        case=read(HERE/'methods/CASE_MANIFEST.json');matrix=read(HERE/'RUN_MATRIX_90.json')['jobs']
        self.assertEqual(len(matrix),90)
        for j in matrix:self.assertEqual(j['case_sha256'],case[j['candidate_id']])

    def recovery_fixture(self,new_probes):
        changed={r['candidate_id'] for r in read(HERE/'RELEASE_PROTOCOL.json')['new_cyclist_recovery']}
        records=[]
        for i in read(HERE/'RECOVERY_30.json')['instances']:
            cid=i['candidate_id'];r=dict(candidate_id=cid,physical_substrate_accepted=True)
            if cid in changed:
                r.update(current_case_sha256=sha(HERE/i['case_file']),new_physical_probes=[dict(candidate_id=cid,physical_reference_passed=True)]*new_probes)
            records.append(r)
        return dict(records=records)

    def test_parent_proof_is_required_before_freeze(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):build(Path(td),dict(records={}),self.recovery_fixture(3),None)

    def test_missing_cyclist_probes_cannot_enter_90_formal_matrix(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);state=dict(parent_verified=read(HERE/'PARENT_BINDING.json')['state_sha256'],records={})
            route_fixture(out)
            result=build(out,state,self.recovery_fixture(0),None)
            self.assertFalse(result['recovery_ready']);self.assertFalse(result['main_ready'])
            self.assertEqual(len([g for g in result['consolidated_gaps'] if g['group']=='RECOVERY_PHYSICAL']),4)
            with self.assertRaises(ValueError):validate(out/'freeze/RECOVERY_QUALIFICATION.json','recovery')

    def test_qualified_recovery_and_unqualified_main_are_separate_gates(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);state=dict(parent_verified=read(HERE/'PARENT_BINDING.json')['state_sha256'],records={})
            route_fixture(out)
            result=build(out,state,self.recovery_fixture(3),None)
            self.assertTrue(result['recovery_ready']);self.assertFalse(result['main_ready'])
            q,m=validate(out/'freeze/RECOVERY_QUALIFICATION.json','recovery');self.assertEqual(len(m),90)
            with self.assertRaises(ValueError):validate(out/'freeze/MAIN_QUALIFICATION.json','main')
            # Per-instance proof tampering invalidates the sealed qualification.
            proof=out/'freeze/evidence/RECOVERY_INSTANCES.json';data=read(proof);data['records'][0]['physical_accepted']=False;write(proof,data)
            with self.assertRaises(ValueError):validate(out/'freeze/RECOVERY_QUALIFICATION.json','recovery')

    def test_no_method_core_or_m1_parameter_retuning(self):
        prior=read(HERE/'METHOD_LOCK.json')['modules']
        for n in ['m1_baseline.py','M1_CONFIG.json','recovery_candidate.py','navigation_control.py','common_input.py','bridge_runtime.py','online_contract.py']:
            self.assertEqual(sha(HERE/'methods'/n),prior[n])

    def test_synthetic_complete_freeze_has_400_pairs_and_rejects_case_tampering(self):
        # Structural fixture only; temporary synthetic outcomes are not published
        # as calibration or qualification evidence.
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);case=read(HERE/'heldout_runtime/cases/GHO_LAYOUT_01.json');case['candidate_id']='GHO_HOLDOUT_01'
            write(out/'selected_cases/GHO_HOLDOUT_01.json',case)
            write(out/'heldout_history.json',dict(eligible_for_reserved_probe=True,scope='SYNTHETIC_TEST_ONLY'))
            write(out/'heldout_physical/summary.json',dict(physical_repeat_qualified_count=1,scope='SYNTHETIC_TEST_ONLY'))
            live={c:dict(reference_clean=True,prefix_verified=True,coast={},reference={}) for c in ['C0','C1']}
            held=dict(qualified_case='selected_cases/GHO_HOLDOUT_01.json',live=live)
            state=dict(parent_verified=read(HERE/'PARENT_BINDING.json')['state_sha256'],records={})
            by={f:[] for f in ['GHO','ULT','IVI','CUT','RTV']}
            for r in read(HERE/'RISK_SOURCES.json'):by[r['family']].append(r['candidate_id'])
            by['GHO'].append('GHO_HOLDOUT_01')
            for family,ids in by.items():
                for index,cid in enumerate(sorted(ids)):
                    for repeat in range(3):
                        report=dict(execution_complete=True,prefix_verified=True,risk_outcome='TARGET_CONTACT_WITH_DELAYED_REFERENCE' if index<3 else 'CLEAN_DELAYED_REFERENCE')
                        state['records']['risk_'+cid+'_r'+str(repeat)]=dict(report=report)
            route_fixture(out)
            report=build(out,state,self.recovery_fixture(3),held)
            self.assertTrue(report['main_ready']);self.assertTrue(report['recovery_ready'])
            _,matrix=validate(out/'freeze/MAIN_QUALIFICATION.json','main');self.assertEqual(len(matrix),400)
            self.assertEqual(sum(j['held_out_layout'] for j in matrix),8)
            file=out/'freeze/cases/GHO_HOLDOUT_01.json';altered=read(file);altered['target_speed_mps']+=.1;write(file,altered)
            with self.assertRaises(ValueError):validate(out/'freeze/MAIN_QUALIFICATION.json','main')


def route_fixture(out):
    # Synthetic schema fixture only. No actual route qualification is claimed.
    names=read(HERE/'methods/CASE_MANIFEST.json')
    for cid in names:
        f=HERE/'methods/cases'/(cid+'.json')
        if f.exists():write(out/'published_routes'/(cid+'.json'),dict(accepted=True,case_sha256=sha(f),map_sha256=read(f)['opendrive_sha256'],scope='SYNTHETIC_TEST_ONLY'))
    f=out/'selected_cases/GHO_HOLDOUT_01.json'
    if f.exists():write(out/'published_routes/GHO_HOLDOUT_01.json',dict(accepted=True,case_sha256=sha(f),map_sha256=read(f)['opendrive_sha256'],scope='SYNTHETIC_TEST_ONLY'))

if __name__=='__main__':unittest.main()
