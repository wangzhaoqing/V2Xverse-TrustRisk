"""Audit protocol negatives; fixtures are not physical/native safety proofs."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import audit_native_joint_control as audit
from audit_interaction_levels import digest as field_digest


def row(frame=100):
    own=dict(step=0,world_frame=frame,timestamp=1.,source='typed protocol test only')
    own['sha256']=audit.digest(own);command=dict(steer=0.,throttle=0.,brake=1.)
    return dict(frame=frame,step=0,raw_time_s=1.,current_own_state=own,actual_returned_control=command,
        control=command,actual_manager_level=None,contract=audit.TICK_CONTRACT,manifest_sha256='f'*64,
        native_bridge_deployed=True,return_kind='BOOTSTRAP',fresh_perception=False,
        command_has_clearance_certificate=False,owned_riskfield_active=False,phase='bootstrap')


def hud(r):
    return dict(frame=r['frame'],step=r['step'],level=r['actual_manager_level'],
        actual_returned_control=r['actual_returned_control'],actual_control_certified=False,riskfield_active=False)


class ProtocolTests(unittest.TestCase):
    def qualification(self):
        own=dict(step=20);candidate={k:dict(ok=True) for k in
            ('contact','road','nominal_road','driving_surface','route_corridor')}
        candidate.update(execution_bounds_road=[dict(ok=True),dict(ok=True)],execution_prefix=dict(ok=True,own_state=own,
            control=dict(kind='NAV_longitudinal_domain',domain=dict(throttle=[0.,1.],brake=[0.,1.],simultaneous=False)),
            model=dict(request=dict(command_kind='NAV_longitudinal_domain'))))
        h=dict(step=20,candidate=candidate,alignment=dict(ok=True),nominal_execution=dict(execution_source='NAV_PP_V1_held_nominal_steer_v1'))
        f=dict(step=20,field_built=True,gate='selected',tracks=[],reference=[],prefix_roi_seed=dict(own_state=own),handoff=h)
        f['requested_handoff_qualification']=dict(gate='handoff',field_built=True,step=20,raw_level=0,
            genuine_NAV_proof_sha256=audit.digest(candidate),alignment=h['alignment'])
        return dict(step=20,evidence=dict(field_sha256=field_digest(f))),f

    def test_qualification_restoration_keeps_original_frame_immutable_and_is_not_clearance(self):
        row_,frame=self.qualification();before=copy.deepcopy((row_,frame))
        restored,qualification,receipt=audit._qualification(row_,frame)
        self.assertEqual((row_,frame),before);self.assertEqual(qualification['gate'],'handoff')
        self.assertEqual(restored['evidence']['field_sha256'],field_digest(qualification))
        self.assertTrue(receipt['restored']);self.assertNotIn('verified',receipt)
        # This is only structural binding. audit() still invokes the separate
        # original-source NAV physical worker before compliance can pass.

    def test_fake_bank_NAV_and_wrong_field_or_proof_cannot_qualify_release(self):
        for changed in ('field','hash','bank_domain','step'):
            r,f=self.qualification()
            if changed=='field':f['tracks']=[dict(injected=True)]
            elif changed=='hash':f['requested_handoff_qualification']['genuine_NAV_proof_sha256']='0'*64
            elif changed=='step':f['handoff']['step']=24;r['evidence']['field_sha256']=field_digest(f)
            else:
                f['handoff']['candidate']['execution_prefix']['control']['kind']='new_actual_bank'
                f['requested_handoff_qualification']['genuine_NAV_proof_sha256']=audit.digest(f['handoff']['candidate'])
                r['evidence']['field_sha256']=field_digest(f)
            with self.assertRaises(ValueError,msg=changed):audit._qualification(r,f)

    def test_typed_bootstrap_no_result_is_not_invented_L0(self):
        r=row();out=audit.validate_actual_rows([r],[hud(r)],'f'*64)
        self.assertEqual(out['errors'],[]);self.assertEqual(out['sequence'],[])
        bad=hud(r);bad['level']=0
        self.assertTrue(audit.validate_actual_rows([r],[bad],'f'*64)['errors'])

    def test_control_HUD_frame_freshness_and_own_mutations_fail(self):
        for change in ('hud','frame','own','fresh','certified'):
            r=row();h=hud(r)
            if change=='hud':h['actual_returned_control']=dict(steer=0.,throttle=.2,brake=0.)
            elif change=='frame':h['frame']+=1
            elif change=='own':r['current_own_state']['timestamp']+=.001
            elif change=='fresh':r['fresh_perception']=True
            else:r['command_has_clearance_certificate']=1
            self.assertTrue(audit.validate_actual_rows([r],[h],'f'*64)['errors'],change)

    def test_only_explicit_same_clock_supersession_can_replace_record(self):
        r=row();replacement=copy.deepcopy(r);replacement['supersedes_prior_same_frame_record']=True
        rows,count=audit._canonical_frames([r,replacement]);self.assertEqual(count,1);self.assertEqual(len(rows),1)
        with self.assertRaisesRegex(ValueError,'duplicate'):audit._canonical_frames([r,r])
        replacement['raw_time_s']+=.01
        with self.assertRaisesRegex(ValueError,'clock'):audit._canonical_frames([r,replacement])
        new=row(101);new['raw_time_s']=1.05
        self.assertEqual(len(audit._canonical_frames([r,new])[0]),2)

    def test_runtime_override_requires_real_current_own_commit_and_full_brake(self):
        r=row();r.update(actual_manager_level=3,phase='fail_closed')
        request=dict(frame=r['frame'],raw_time_s=r['raw_time_s'],own_state_sha256=r['current_own_state']['sha256'],
            actual_control=r['actual_returned_control'],level=3)
        receipt=dict(committed=True,request_sha256=audit.digest(request))
        r['details']=dict(runtime_state_override=dict(committed=True,request=request,receipt=receipt))
        self.assertFalse(audit.validate_actual_rows([r],[hud(r)],'f'*64)['errors'])
        for change in ('receipt','own','control','certificate'):
            bad=copy.deepcopy(r)
            if change=='receipt':bad['details']['runtime_state_override']['receipt']['request_sha256']='0'*64
            elif change=='own':bad['details']['runtime_state_override']['request']['own_state_sha256']='0'*64
            elif change=='control':bad['actual_returned_control']=dict(steer=0.,throttle=.1,brake=0.)
            else:bad['command_has_clearance_certificate']=True
            self.assertTrue(audit.validate_actual_rows([bad],[hud(bad)],'f'*64)['errors'],change)

    def test_missing_independent_source_hash_stays_unsupported_and_compat_keys_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            trial=Path(tmp)/'campaign/case/P26/attempt_1';trial.mkdir(parents=True)
            result=audit.audit(trial)
        self.assertEqual(result['native_joint_control_compliance'],'unsupported')
        self.assertFalse(result['source_verified']);self.assertEqual(result['v2_compliance'],'failed')
        for key in ('enabled','l3_entries','hud_control_mismatches','observed','expected_source_manifest_sha256'):
            self.assertIn(key,result)

    def test_source_manifest_requires_exact_set_bytes_and_safe_source_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            trial=Path(tmp);runtime=trial/'kinodynamic_runtime';runtime.mkdir()
            source=runtime/'helper.py';source.write_text('value=1\n')
            frozen=runtime/'source_manifest.json';frozen.write_text(json.dumps(dict(files={'helper.py':audit.sha(source)})))
            native=trial/'native.py';native.write_text('normalizer=True\n')
            expected=audit.sha(frozen)
            manifest=dict(contract=audit.RUNTIME_CONTRACT,source_manifest_sha256=expected,monitor_mode='joint_convex',
                native_postprocess=dict(path=str(native),sha256=audit.sha(native)),source_hashes={
                    'kinodynamic_runtime/helper.py':audit.sha(source),'kinodynamic_runtime/source_manifest.json':expected})
            path=trial/'kinodynamic_manifest.json';path.write_text(json.dumps(manifest))
            self.assertEqual(audit.verify_sources(trial,expected),manifest)
            source.write_text('value=2\n')
            with self.assertRaisesRegex(ValueError,'source set'):audit.verify_sources(trial,expected)
            source.write_text('value=1\n');(runtime/'extra.py').write_text('unexpected=True\n')
            with self.assertRaisesRegex(ValueError,'source set'):audit.verify_sources(trial,expected)
            (runtime/'extra.py').unlink();manifest['source_hashes']['../outside.py']='0'*64;path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'Unsafe|unsafe'):audit.verify_sources(trial,expected)

    def test_old_audit_native_dispatch_only_when_manifest_present(self):
        import audit_clearance_candidate as legacy
        with tempfile.TemporaryDirectory() as tmp:
            trial=Path(tmp);(trial/'kinodynamic_manifest.json').write_text('{}')
            with mock.patch.object(audit,'audit',return_value={'native':'independent'}) as call:
                self.assertEqual(legacy.audit(trial),{'native':'independent'});call.assert_called_once_with(trial)
            (trial/'kinodynamic_manifest.json').unlink()
            with mock.patch.object(audit,'audit',side_effect=AssertionError('old path changed')):
                with self.assertRaises(FileNotFoundError):legacy.audit(trial)


if __name__=='__main__':unittest.main()
