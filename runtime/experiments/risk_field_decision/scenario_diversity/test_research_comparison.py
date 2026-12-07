import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from audit_clearance_candidate import VERSION, audit, switches
from research_comparison import IDENTITY, arm, comparison, differences, totals


def save(path, value):
    path.write_text(json.dumps(value))


class ComparisonTest(unittest.TestCase):
    def test_repeated_collision_events_do_not_inflate_condition_count(self):
        rows=[dict(safe=False,collision_count=2,stopped_s=10.,interaction_completed=True),
              dict(safe=False,collision_count=0,stopped_s=30.,interaction_completed=False)]
        result=totals(rows,21)
        self.assertEqual(result['collision_events'],2)
        self.assertEqual(result['collision_conditions'],1)
        self.assertEqual(result['collisions'],2) # Backward-compatible historical event count.
        self.assertEqual(result['pending'],19)
        self.assertEqual(result['safe'],0)
        self.assertEqual(result['zero_but_interaction_incomplete'],1)

    def test_reentry_is_measured_in_simulated_time(self):
        a=[(.05,2),(.25,0),(2.99,2),(3.19,0),(6.40,2)]
        self.assertEqual(switches(a),dict(direct_l2_l0=2,reentry_l2_or_l3_within_3s=1))

    def test_missing_or_different_loaded_model_disqualifies_pair(self):
        identity={k:'identical' for k in IDENTITY}
        a=dict(terminal=True,identity=identity)
        for other in (None,'changed'):
            b=dict(terminal=True,identity=dict(identity,loaded_checkpoints=other))
            self.assertEqual(differences(a,b),['loaded_checkpoints'])
        self.assertEqual(differences(a,dict(terminal=False)),['native_terminal'])

    def test_only_terminal_triplets_contribute_to_matched_totals(self):
        with TemporaryDirectory() as temp:
            base=Path(temp)/'base';campaign=Path(temp)/'candidate'
            campaign.mkdir()
            save(campaign/'plan.json',[{'case':'collision'},{'case':'unfinished'}])
            for root,method in [(base,'M2'),(base,'P26'),(campaign,'P26')]:
                p=root/'collision'/method/'attempt_1';p.mkdir(parents=True)
                i={k:'same' for k in IDENTITY}
                i['adapter_hashes']={'agent.yaml':'agent'}
                save(p/'pair_identity.json',i)
                save(p/'runtime_options.json',dict(complete_interaction=True,lead_stop_gate=False,
                        cutin_lane_control=False,scenario_adapter_sha256=dict.fromkeys(
                            ('native_entry.py','route_trigger_fix.py','occluder_layout.py','interaction_observer.py'),'identical')))
                terminal=dict(native_status='Failed',native_records=[{'status':'Failed'}],
                              safe_complete_interaction=False,route_pct=40,observed_seconds=40,
                              stopped_seconds=4,collision_count=1)
                save(p/'result.json',terminal)
                (p/'M2_C0_model_loads.jsonl').write_text(''.join(
                    json.dumps(dict(status='torch.load_returned',path='model.'+ext,
                                    sha256=str(j)*64))+'\n' for j,ext in enumerate(('ckpt','pth'))))
            result=comparison(campaign,base)
            self.assertEqual(result['planned'],2)
            self.assertEqual(result['matched_cases'],['collision'])
            self.assertEqual(result['matched_totals']['candidate']['collisions'],1)
            self.assertEqual(result['candidate_v2_compliance_counts'],{'incomplete_telemetry':1})
            self.assertFalse(result['rows'][1]['candidate']['terminal'])

    def test_false_native_label_cannot_mask_early_exit(self):
        with TemporaryDirectory() as temp:
            folder=Path(temp)
            module=Path(__file__).with_name('level_clearance_v2.py').read_bytes()
            (folder/'level_persistence.py').write_bytes(module)
            save(folder/'runtime_options.json',dict(level_persistence=True,
                level_policy_sha256=hashlib.sha256(module).hexdigest()))
            trace=[];speed=[];hud=[]
            for step,level in enumerate([2,0]):
                row=dict(step=step,raw_level=level,level=level,version=VERSION,
                         now=step*.2,transition='native_level',normal_safe=step==1,
                         dual_observation_current=True)
                trace.append(row)
                hud.append(dict(step=step,scene=[step,row['now']],level=level,temporal_state=row))
                speed.append(dict(step=step,decision={'level':level}))
            for name,rows in [('decision_hud',hud),('M2_C0_speed_audit',speed),('level_transitions',trace)]:
                (folder/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
            result=audit(folder)
            self.assertEqual(result['v2_compliance'],'failed')
            self.assertEqual(result['native_release_hud_or_emergency_violations'],1)

    def test_partial_json_not_counted(self):
        with TemporaryDirectory() as temp:
            f=Path(temp)
            (f/'result.json').write_text('{')
            self.assertFalse(arm(f)['terminal'])


if __name__=='__main__':
    unittest.main()
