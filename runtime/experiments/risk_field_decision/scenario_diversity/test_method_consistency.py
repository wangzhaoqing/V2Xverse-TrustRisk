import hashlib,json,tempfile,unittest
from pathlib import Path
from method_consistency import audit,core_files

class MethodIdentity(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.p=Path(self.tmp.name)/'method';self.p.mkdir()
        self.save('plan.json',[dict(case='A'),dict(case='B')])
        (self.p/'policy').mkdir();(self.p/'policy/logic.py').write_text('threshold=3.0\n')
        self.hashes={'logic.py':hashlib.sha256((self.p/'policy/logic.py').read_bytes()).hexdigest()}
        self.save('policy/hashes.json',self.hashes)
        self.identity=dict(candidate='method',policy_hashes=self.hashes,staged_sha256={'level_persistence.py':'level','l2_field/risk_planner.py':'planner'})
        self.save('A/P26/attempt_1/candidate_identity.json',self.identity)
    def save(self,name,obj):
        p=self.p/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj))
    def test_pending_not_generalization_success(self):
        r=audit(self.p);self.assertEqual(r['decision'],'consistent_for_observed_trials');self.assertEqual(r['pending_cases'],['B'])
    def test_different_algorithm_rejected(self):
        d=dict(self.identity,policy_hashes={'logic.py':'changed'});self.save('B/P26/attempt_1/candidate_identity.json',d)
        self.assertEqual(audit(self.p)['decision'],'inconsistent')
    def test_per_case_staged_core_change_rejected(self):
        d=dict(self.identity,staged_sha256={'level_persistence.py':'level','l2_field/risk_planner.py':'special'})
        self.save('B/P26/attempt_1/candidate_identity.json',d)
        self.assertIn('different_staged_core_from:A',audit(self.p)['issues']['B'])
    def test_identical_core_with_different_fixture_is_allowed(self):
        d=dict(self.identity,staged_sha256=dict(self.identity['staged_sha256'],fixture='different'))
        self.save('B/P26/attempt_1/candidate_identity.json',d)
        self.assertEqual(audit(self.p)['issues'],{})
    def test_terminal_requires_identity(self):
        self.save('B/P26/attempt_1/result.json',{'native_status':'Completed'})
        self.assertIn('terminal_missing_method_identity',audit(self.p)['issues']['B'])
    def test_modified_frozen_parameters_rejected(self):
        (self.p/'policy/logic.py').write_text('threshold=0.1\n')
        self.assertIn('frozen_policy',audit(self.p)['issues'])

    def native(self,case,changed_source=None,solver='viability_solver'):
        folder=self.p/case/'P26/attempt_1'
        files=dict(self.identity['staged_sha256'])
        names=['paired_agent.py','hud_output.py',
            'kinodynamic_runtime/kinodynamic_native/runtime_factory.py',
            'kinodynamic_runtime/kinodynamic_native/planner_hook.py',
            'kinodynamic_runtime/kinodynamic_native/tick_hook.py',
            'kinodynamic_runtime/kinodynamic_native/wire_selection.py',
            'kinodynamic_runtime/kinodynamic_search/nested/core.py']
        for name in names:
            path=folder/name;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text('value=1\n' if name!=changed_source else 'value=2\n')
            files[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        self.save(case+'/P26/attempt_1/candidate_identity.json',dict(self.identity,staged_sha256=files))
        native_hashes={name:files[name] for name in names}
        self.save(case+'/P26/attempt_1/kinodynamic_manifest.json',dict(source_hashes=native_hashes,
            source_manifest_sha256='samefreeze',solver_module=solver,search_budget=dict(maximum_seeds=6),
            monitor_mode='joint_convex',native_postprocess=dict(sha256='sameNative')))
        return folder,files

    def test_native_core_includes_deep_runtime_agent_and_hud_only_when_present(self):
        values=dict(self.identity['staged_sha256'],**{'kinodynamic_runtime/a/deep/core.py':'runtime',
            'paired_agent.py':'agent','hud_output.py':'hud','fixture.py':'fixture'})
        self.assertNotIn('paired_agent.py',core_files(values))
        core=core_files(values,native_manifest=True)
        self.assertEqual(core['kinodynamic_runtime/a/deep/core.py'],'runtime')
        self.assertIn('paired_agent.py',core);self.assertIn('hud_output.py',core);self.assertNotIn('fixture.py',core)

    def test_different_nested_native_runtime_source_is_rejected(self):
        self.native('A');self.native('B',changed_source='kinodynamic_runtime/kinodynamic_search/nested/core.py')
        self.assertIn('different_staged_core_from:A',audit(self.p)['issues']['B'])

    def test_actual_native_source_corruption_after_identity_is_rejected(self):
        folder,_=self.native('A');self.native('B')
        (folder/'kinodynamic_runtime/kinodynamic_native/wire_selection.py').write_text('corrupt=True\n')
        errors=audit(self.p)['issues']['A']
        self.assertIn('native_staged_source_changed:kinodynamic_runtime/kinodynamic_native/wire_selection.py',errors)

    def test_different_native_solver_configuration_is_rejected(self):
        self.native('A');self.native('B',solver='priority_solver')
        self.assertIn('different_native_runtime_configuration_from:A',audit(self.p)['issues']['B'])

    def test_explicit_approved_anchor_configuration_is_identical_across_trials(self):
        self.native('A',solver='anchor_solver');self.native('B',solver='anchor_solver')
        self.assertEqual(audit(self.p)['issues'],{})

    def test_native_manifest_missing_or_unrecorded_entry_is_rejected(self):
        folder,files=self.native('A');(folder/'kinodynamic_manifest.json').unlink()
        self.assertIn('native_runtime_manifest_missing',audit(self.p)['issues']['A'])
        folder,files=self.native('A');del files['paired_agent.py']
        self.save('A/P26/attempt_1/candidate_identity.json',dict(self.identity,staged_sha256=files))
        self.assertIn('missing_native_runtime_core_identity',audit(self.p)['issues']['A'])
if __name__=='__main__':unittest.main()
