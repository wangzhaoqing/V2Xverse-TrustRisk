"""Read-only report summarisation checks; never generate a success report."""
import copy
import hashlib
import json
from pathlib import Path
import unittest

import report_trials as report


class ReportEvidenceTests(unittest.TestCase):
    def normalization(self):
        return dict(required=True,contract=report.NORMALIZATION_CONTRACT,
            source_relative_path=report.NORMALIZATION_SOURCE,source_sha256=report.NORMALIZATION_SHA256,
            staged_source=report.NORMALIZATION_SNAPSHOT,source_pinned=True,
            selected_rebuilt=1,handoff_rebuilt=1,emergency_rebuilt=1,inactive_rebuilt=1,
            control_records_rebuilt=4,raw_to_final_changed_records=1,
            brake_deadband_records=1,throttle_cutoff_records=0,error=None)

    def test_final_command_summary_binds_real_source_and_retains_role_counts(self):
        measurement=self.measurement();p=measurement['progressive']
        p.update(native_command_postprocess_required=True,normalized_command_summary=self.normalization())
        before=copy.deepcopy(measurement)
        evidence=report.execution_evidence(measurement)
        self.assertEqual(measurement,before)
        self.assertEqual(evidence['normalized_command']['brake_deadband_records'],1)
        base=dict(applied_selections=1,native_false_independently_certified=0,
            max_selected_command_speed_mps=2.,max_abs_requested_shift_m=.5,
            max_actual_speed_at_selected_decision_mps=1.,max_actual_speed_during_selected_execution_mps=1.,
            execution_validation=evidence)
        total=report.motion_totals([dict(candidate_motion=base)],'candidate')['execution_validation']
        self.assertEqual(total['final_command_normalization_conditions'],1)
        self.assertEqual(total['final_command_normalization_summary']['control_records_rebuilt'],4)
        self.assertIsNone(report.execution_evidence(self.measurement())['normalized_command'])

    def test_missing_or_failed_final_command_evidence_cannot_become_pass(self):
        measurement=self.measurement();p=measurement['progressive']
        p['native_command_postprocess_required']=True
        with self.assertRaisesRegex(ValueError,'缺少最终控制'):report.execution_evidence(measurement)
        for key,value in [('source_sha256','a'*64),('source_pinned',False),('error','actual command differs'),
                          ('control_records_rebuilt',5),('raw_to_final_changed_records',0),('selected_rebuilt',2)]:
            with self.subTest(key=key):
                p['normalized_command_summary']=self.normalization()
                p['normalized_command_summary'][key]=value
                with self.assertRaises(ValueError):report.execution_evidence(measurement)

    def measurement(self):
        return dict(progressive=dict(execution_controller='L2_GEOMETRIC_ACCEL_V1',
            execution_control_rebuilt=[dict(step=24,steer=-.2,throttle=.1,brake=0.)],
            immediate_brake_bounds=[dict(step=24,maximum_change_from_native_slow_m=.3)],
            tracking_bound_max_m=.12,
            prior_execution_tube=dict(required=True,numeric_allowance_m=.001,
                sampling_clock_s=.05,checked_ticks=4,certificates=1,
                maximum_outside_m=.0002,violations=[],
                intervals=[dict(step=24,checked_ticks=4,bound_at_decision_m=.06)],
                extent_source='the_previous_decision_effective_extent_before_any_future_residual',
                scope='actual_50ms_body_samples_inside_the_previously_certified_tube; not_between_tick_proof')))

    def test_new_control_and_prior_tube_summarise_original_measurement_without_mutation(self):
        measurement=self.measurement();before=copy.deepcopy(measurement)
        result=report.execution_evidence(measurement)
        self.assertEqual(measurement,before)
        self.assertEqual(result['controls_independently_rebuilt'],1)
        self.assertEqual(result['max_abs_rebuilt_steer'],.2)
        self.assertEqual(result['immediate_brake_records'],1)
        self.assertEqual(result['prior_tube']['checked_ticks'],4)
        self.assertEqual(result['prior_tube']['violation_count'],0)
        self.assertEqual(result['prior_tube']['max_bound_at_decision_m'],.06)
        self.assertEqual(result['retrospective_tracking_bound_max_m'],.12)

    def test_legacy_p2_absent_new_evidence_is_unrecorded_instead_of_a_pass(self):
        path=report.HERE/'trials/p2/GHO_Q09/C1/run/measurement.json'
        before=hashlib.sha256(path.read_bytes()).hexdigest()
        measurement=json.loads(path.read_text())
        result=report.execution_evidence(measurement)
        self.assertIsNone(result['execution_controller'])
        self.assertIsNone(result['controls_independently_rebuilt'])
        self.assertFalse(result['prior_tube_recorded'])
        self.assertIsNone(result['prior_tube'])
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),before)

    def test_prior_tube_counter_disagreement_is_not_silently_reported(self):
        measurement=self.measurement()
        measurement['progressive']['prior_execution_tube']['checked_ticks']=5
        with self.assertRaisesRegex(ValueError,'计数不一致'):
            report.execution_evidence(measurement)

    def test_actual_command_prefix_keeps_negative_backup_and_measured_coverage_separate(self):
        measurement=self.measurement();p=measurement['progressive']
        p.update(execution_prefix_required=True,execution_prefix_summary=dict(
            contract='causal_rear_axle_execution_prefix_v1',source_pinned=True,
            source_sha256={key:'a'*64 for key in ('l2_field/execution_prefix.py',
                'l2_field/prefix_contact.py','navigation_control.py','scene_geometry.py')},
            selected_certificates=1,handoff_certificates=0,advisory_backup_certificates=1,
            actual_emergency_certificates=0,backup_false=1,emergency_false=0,unavailable=0,
            branches=30,node_dt_s=.005,horizon_s=.2,fixed_residual_endpoint_error_m=.04,
            parameter_domain_guarantee=False,dynamics_guarantee=False),
            prior_execution_prefix_hull=dict(required=True,checked_ticks=4,certificates=1,
                maximum_outside_m=.0003,violations=[],intervals=[dict(step=24,checked_ticks=4)],
                numeric_allowance_m=.001,sampling_clock_s=.05,body_extent='actual physical box',
                error_support='fixed before execution',scope='discrete observed ticks'))
        before=copy.deepcopy(measurement);evidence=report.execution_evidence(measurement)
        self.assertEqual(before,measurement)
        self.assertEqual(evidence['execution_prefix']['backup_false'],1)
        self.assertEqual(evidence['prior_execution_prefix_hull']['checked_ticks'],4)
        self.assertEqual(evidence['prior_execution_prefix_hull']['violation_count'],0)
        base=dict(applied_selections=1,native_false_independently_certified=0,
            max_selected_command_speed_mps=2.,max_abs_requested_shift_m=.5,
            max_actual_speed_at_selected_decision_mps=1.,max_actual_speed_during_selected_execution_mps=1.,
            execution_validation=evidence)
        combined=report.motion_totals([dict(candidate_motion=base)],'candidate')['execution_validation']
        self.assertEqual(combined['actual_command_prefix_conditions'],1)
        self.assertEqual(combined['actual_command_prefix_summary']['backup_false'],1)
        self.assertEqual(combined['prior_command_prefix_checked_ticks'],4)
        self.assertEqual(combined['prior_command_prefix_violation_count'],0)
        current=p['execution_prefix_summary']
        current.update(branches=None,model_contract=report.CARRYOVER_MODEL,
                       longitudinal_response_contract=report.CARRYOVER,
                       branch_count_histogram={'30':1,'40':1})
        self.assertEqual(report.execution_evidence(measurement)['execution_prefix'],current)
        current['branch_count_histogram']['40']=2
        with self.assertRaisesRegex(ValueError,'分支统计'):
            report.execution_evidence(measurement)
        current['branch_count_histogram']['40']=1
        p['prior_execution_prefix_hull']['checked_ticks']=5
        with self.assertRaisesRegex(ValueError,'计数不一致'):report.execution_evidence(measurement)

    def test_absent_legacy_prefix_is_unknown_and_new_required_prefix_cannot_be_omitted(self):
        measurement=self.measurement();measurement['progressive']['execution_prefix_required']=False
        measurement['progressive']['prior_execution_prefix_hull']=dict(required=False,checked_ticks=0)
        evidence=report.execution_evidence(measurement)
        self.assertIsNone(evidence['execution_prefix'])
        self.assertIsNone(evidence['prior_execution_prefix_hull'])
        measurement['progressive']['execution_prefix_required']=True
        with self.assertRaisesRegex(ValueError,'缺少实际首控制'):report.execution_evidence(measurement)

    def test_road_preview_fallback_is_reported_as_ranking_without_execution_claim(self):
        # Report-only data derived in memory from a rejected partial run;
        # this neither generates a native receipt nor accepts that run.
        path=report.HERE/'trials/p18/RTV_Q08/C0/run/measurement.json'
        measurement=json.loads(path.read_text());p=measurement['progressive']
        selected=p['execution_prefix_summary']['selected_certificates']
        p.update(control_preview_required=True,control_preview_summary=dict(
            contract='same_command_road_preview_ranking_v1',source_pinned=True,
            source_sha256={key:'b'*64 for key in ('l2_field/control_preview.py',
                'l2_field/execution_prefix.py','l2_field/risk_planner.py')},
            ranking_frames=selected+1,selected_certificates=selected,preview_true_selected=selected-1,
            fallback_selected=1,budget_fallback_selected=0,pool_fallback_selected=0,
            unavailable_fallback_selected=1,no_core_safe_frames=1,
            attempts=selected+2,available_attempts=selected+1,unavailable_attempts=1,
            road_pass_attempts=selected-1,road_fail_attempts=2,maximum_attempts_per_frame=19,
            horizon_s=.4,actual_horizon_s=.2,dt_s=.005,error_endpoint_m=.08,
            ranking_only=True,preview_contact_evaluated=False,preview_is_execution_or_dynamics_guarantee=False))
        before=copy.deepcopy(measurement);evidence=report.execution_evidence(measurement)
        self.assertEqual(measurement,before)
        self.assertEqual(evidence['control_preview']['unavailable_fallback_selected'],1)
        self.assertFalse(evidence['control_preview']['preview_contact_evaluated'])
        base=dict(applied_selections=selected,native_false_independently_certified=0,
            max_selected_command_speed_mps=2.,max_abs_requested_shift_m=.5,
            max_actual_speed_at_selected_decision_mps=1.,max_actual_speed_during_selected_execution_mps=1.,
            execution_validation=evidence)
        total=report.motion_totals([dict(candidate_motion=base)],'candidate')['execution_validation']
        self.assertEqual(total['control_preview_summary']['fallback_selected'],1)
        self.assertTrue(total['control_preview_is_ranking_only'])
        self.assertFalse(total['control_preview_is_actual_execution_or_contact_guarantee'])
        p['control_preview_summary']['preview_contact_evaluated']=True
        with self.assertRaisesRegex(ValueError,'接触保证'):report.execution_evidence(measurement)

    def test_aggregate_keeps_measured_coverage_and_absent_legacy_distinct(self):
        base=dict(applied_selections=1,native_false_independently_certified=0,
            max_selected_command_speed_mps=4.,max_abs_requested_shift_m=2.,
            max_actual_speed_at_selected_decision_mps=3.,max_actual_speed_during_selected_execution_mps=3.)
        current=dict(base,execution_validation=report.execution_evidence(self.measurement()))
        legacy=dict(base,execution_validation=report.execution_evidence({'progressive':{}}))
        result=report.motion_totals([dict(candidate_motion=current),dict(candidate_motion=legacy)],'candidate')
        evidence=result['execution_validation']
        self.assertEqual(evidence['conditions_with_control_proof'],1)
        self.assertEqual(evidence['conditions_with_prior_tube'],1)
        self.assertEqual(evidence['prior_tube_checked_ticks'],4)
        self.assertEqual(evidence['prior_tube_violation_count'],0)
        self.assertTrue(evidence['missing_evidence_is_not_a_pass'])

    def test_lazy_negative_plan_totals_remain_unknown_and_recovery_is_separate(self):
        # A report-only fixture derived from archived evidence, never a new
        # native outcome or an accepted P17 certificate.
        path=report.HERE/'trials/p16/RTV_Q08/C0/run/measurement.json'
        measurement=json.loads(path.read_text())
        surface=measurement['progressive']['driving_surface_summary']
        surface.update(contract='sampled_physical_body_with_initial_tracking_margin_recovery_v2',
            planned_grid_points=None,planned_query_points=None,
            unmaterialized_certificates=1,selected_recovery_certificates=1,
            physical_component_recorded=2,physical_component_false=0,
            tracking_effective_component_false=1)
        evidence=report.execution_evidence(measurement)
        base=dict(applied_selections=1,native_false_independently_certified=0,
            max_selected_command_speed_mps=2.,max_abs_requested_shift_m=.5,
            max_actual_speed_at_selected_decision_mps=1.,max_actual_speed_during_selected_execution_mps=1.,
            execution_validation=evidence)
        result=report.motion_totals([dict(candidate_motion=base)],'candidate')['execution_validation']
        self.assertIsNone(result['driving_plan_totals']['planned_grid_points'])
        self.assertEqual(result['driving_component_evidence']['selected_recovery_certificates']['known_total'],1)
        self.assertEqual(result['driving_component_evidence']['physical_component_false']['known_total'],0)
        surface['independent_map_query']=True
        with self.assertRaises(ValueError):report.execution_evidence(measurement)

    def test_actual_trajectory_render_preserves_partial_coverage_and_no_smoothness_claim(self):
        analysis=dict(scope='test actual 50ms scope',summary=dict(
            paired_safe_full_route_conditions=2,endpoint_matched_path_length_conditions=1,
            path_length_sum_m=dict(baseline=20.,candidate=21.),
            pooled_tangential_acceleration_rms_mps2=dict(baseline=1.,candidate=1.2),
            pooled_lateral_acceleration_rms_mps2=dict(baseline=.2,candidate=.3),
            pooled_moving_path_curvature_rms_inv_m=dict(baseline=None,candidate=None)))
        rendered='\n'.join(report.trajectory_markdown(analysis))
        self.assertIn('完整安全通行配对2个',rendered)
        self.assertIn('条件1个',rendered)
        self.assertIn('| 20.00 | 21.00 |',rendered)
        self.assertIn('不自动导出“更平滑”结论',rendered)


if __name__=='__main__':
    unittest.main()
