import copy
import unittest
from timing_review import select_samples


def fixture():
    raw=[];controls=[];scene=[];completed=[]
    for step,phase in [(12,True),(44,True),(180,False),(184,False)]:
        raw.append(dict(version='TR_DECISION_TIMING_V1',context=dict(step=step,staging=step<=40,cuda_launch_blocking='1',manager_index=0),status='RETURNED',wall_ms=80.,budget_ms=200.,deadline_missed=False,synchronization='HOST_WALL_NO_ACCELERATOR_COMPLETION_GUARANTEE'))
        controls.append(dict(step=step,frame=step+1000,computed_provider='METHOD',provider='STAGING' if phase else 'METHOD',fixed_staging_brake=phase,unchanged_method_object=not phase))
        scene.append(dict(frame=step+1000,staging=phase))
        completed.append(dict(state='INFERENCE_COMPLETED',step=step))
    return raw,controls,scene,completed


class PhaseJoinTests(unittest.TestCase):
    def test_extended_start_delay_is_excluded_by_actual_phase(self):
        r,c,s,d=fixture();selected,audit=select_samples(r,c,s,d)
        self.assertEqual([x['context']['step'] for x in selected],[180,184])
        self.assertEqual(audit['staging_calls_excluded'],2)
        self.assertEqual(audit['raw_context_phase_disagreement_steps'],[44])
        self.assertIs(selected[0],r[2])

    def test_no_raw_mutation(self):
        data=fixture();before=copy.deepcopy(data);select_samples(*data);self.assertEqual(data,before)

    def test_missing_or_extra_call_rejected(self):
        for mode in ['missing','extra']:
            r,c,s,d=fixture()
            if mode=='missing':r.pop()
            else:r.append(dict(r[-1],context=dict(r[-1]['context'],step=188)))
            with self.assertRaises(ValueError):select_samples(r,c,s,d)

    def test_duplicate_call_rejected(self):
        r,c,s,d=fixture();r.append(copy.deepcopy(r[-1]))
        with self.assertRaises(ValueError):select_samples(r,c,s,d)

    def test_exact_frame_required(self):
        r,c,s,d=fixture();s[-1]['frame']+=1
        with self.assertRaises(ValueError):select_samples(r,c,s,d)

    def test_replaced_active_control_rejected(self):
        r,c,s,d=fixture();c[-1]['unchanged_method_object']=False
        with self.assertRaises(ValueError):select_samples(r,c,s,d)

    def test_deadline_record_must_match_wall_time(self):
        r,c,s,d=fixture();r[-1]['wall_ms']=201.
        with self.assertRaises(ValueError):select_samples(r,c,s,d)

    def test_inference_coverage_required(self):
        r,c,s,d=fixture();d.pop()
        with self.assertRaises(ValueError):select_samples(r,c,s,d)

if __name__=='__main__':unittest.main()
