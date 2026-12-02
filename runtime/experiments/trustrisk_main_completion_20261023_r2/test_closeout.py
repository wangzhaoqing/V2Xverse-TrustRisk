import copy,hashlib,json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'methods'))
from native_terminal import make_tick,terminal_cause,VERSION
from formal_metrics import evaluate
from common_input import filter_packets
from run_matrix_v2 import validate as validate_qualification
from history_check import conflict,check_history

def read(p):return json.loads(p.read_text(encoding='utf8'))
class AgentError(RuntimeError):pass
PilotEnd=type('PilotEnd',(RuntimeError,),{'__module__':'gho_scene'})

def native_record(contact=False):
    return dict(status='Failed' if contact else 'Completed',scores=dict(score_route=50 if contact else 100),
                infractions=dict(collisions_pedestrian=['native event'] if contact else [],collisions_vehicle=[],collisions_layout=[]))

class Tests(unittest.TestCase):
    def test_terminal_uses_native_tree_without_adding_controls_or_world_ticks(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);(folder/'M0_C1_terminal.json').write_text(json.dumps(dict(reason='COLLISION',frame=12,events=[dict(frame=12)])))
            called=[];tree=SimpleNamespace(tick_once=lambda:called.append('criterion'))
            manager=SimpleNamespace(scenario_tree=[tree],_running=True)
            def original(m,t):raise AgentError(PilotEnd('TRUSTRISK_PILOT_TERMINAL:COLLISION'))
            make_tick(original,AgentError,lambda:12,lambda:str(folder/'M0_C1_timing.jsonl'))(manager,None)
            self.assertEqual(called,['criterion']);self.assertFalse(manager._running)
            rec=read(folder/'native_terminal_receipt.json');self.assertEqual(rec['world_ticks_added'],0);self.assertFalse(rec['scores_rewritten'])

    def test_true_agent_errors_and_invalid_scene_terminals_are_not_swallowed(self):
        for error in [ValueError('TRUSTRISK_PILOT_TERMINAL:COLLISION'),PilotEnd('TRUSTRISK_PILOT_TERMINAL:INVALID_TARGET_TRACKING')]:
            def original(m,t):raise AgentError(error)
            tick=make_tick(original,AgentError,lambda:12,lambda:'unused')
            with self.assertRaises(AgentError):tick(SimpleNamespace(),None)

    def test_terminal_receipt_wrong_frame_or_missing_native_tree_fails(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td);f=path/'M0_C1_terminal.json'
            def original(m,t):raise AgentError(PilotEnd('TRUSTRISK_PILOT_TERMINAL:COLLISION'))
            tick=make_tick(original,AgentError,lambda:12,lambda:str(path/'M0_C1_timing.jsonl'))
            for frame in [11,12]:
                f.write_text(json.dumps(dict(reason='COLLISION',frame=frame,events=[dict(frame=frame)])))
                with self.assertRaises(RuntimeError):tick(SimpleNamespace(scenario_tree=[]),None)
            self.assertFalse((path/'native_terminal_receipt.json').exists())

    def test_missing_native_collision_not_imputed_from_callback(self):
        terminal=dict(reason='COLLISION',frame=12)
        receipt=dict(version=VERSION,reason='COLLISION',frame=12,scores_rewritten=False,world_ticks_added=0,ego_controls_added=0)
        end=dict(terminal=terminal,collision_events=[dict(frame=12)])
        r=evaluate([native_record(False)],end,'COLLISION',receipt,[],True)
        self.assertIn('CALLBACK_COLLISION_NOT_RECORDED_BY_NATIVE_CRITERION',r['errors'])
        r=evaluate([native_record(True)],end,'COLLISION',receipt,[],True)
        self.assertTrue(r['endpoint_complete']);self.assertTrue(r['collision']);self.assertFalse(r['route_completed'])
        self.assertFalse(evaluate([],end,'COLLISION',receipt,[],True)['endpoint_complete'])

    def test_blocked_counts_as_method_result_not_invalid_scene(self):
        r=native_record();r['status']='Failed - Agent got blocked'
        result=evaluate([r],dict(collision_events=[]),'EVALUATOR_BLOCKED',{},[],True)
        self.assertTrue(result['endpoint_complete']);self.assertTrue(result['blocked']);self.assertFalse(result['route_completed'])

    def test_all_thirty_instances_have_distinct_actual_start_and_matched_reference_clock(self):
        rows=read(HERE/'RECOVERY_30.json')['instances'];self.assertEqual(len(rows),30)
        starts={};windows=[]
        for r in rows:
            p=HERE/r['case_file'];c=read(p)
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),r['case_sha256'])
            starts.setdefault(r['state'],set()).add((c['ego_path'][0]['x'],c['ego_path'][0]['y']))
            ref=c['physical_reference_case'];route=ref.get('hold_path') if r['state']=='R3B' else ref['ego_path']
            self.assertEqual(route[0],c['ego_path'][0]);self.assertEqual(ref['target_path'],c['target_path'])
            self.assertEqual(ref['declared_schedule'],c['recovery_schedule'])
            self.assertAlmostEqual(ref['conflict_s'],c['conflict_ego_s'])
            if r['state']=='R1B':windows.append(c['recovery_schedule']['drop_window_s'])
        self.assertTrue(all(len(x)==5 for x in starts.values()));self.assertEqual(len({tuple(w) for w in windows}),5)
        for w in windows:
            self.assertEqual(filter_packets([1],w[0],w),([],True));self.assertEqual(filter_packets([1],w[1],w),([1],False))

    def test_main50_and_method_bytes_reused_exactly(self):
        for r in read(HERE/'INSTANCE_REUSE_50.json')['records']:
            self.assertEqual(hashlib.sha256((HERE/'methods'/r['case_file']).read_bytes()).hexdigest(),r['case_sha256'])
        for name,h in read(HERE/'METHOD_LOCK.json')['modules'].items():
            self.assertEqual(hashlib.sha256((HERE/'methods'/name).read_bytes()).hexdigest(),h)

    def test_400_and_90_matrices_paired_and_unique(self):
        for name,count,methods in [('RUN_MATRIX_400.json',400,{'M0','M1','M2','O_CV'}),('RUN_MATRIX_90.json',90,{'M0','M1','M2'})]:
            rows=read(HERE/name)['jobs'];self.assertEqual(len(rows),count);self.assertEqual(len({r['job_id'] for r in rows}),count)
            groups={}
            for r in rows:groups.setdefault((r['candidate_id'],r['condition']),set()).add(r['method'])
            self.assertTrue(all(m==methods for m in groups.values()))

    def test_no_blank_qualification_or_package_mismatch_can_start_formal_runs(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'q.json';p.write_text('{}')
            with self.assertRaises(ValueError):validate_qualification(p,'main')

    def test_history_positive_match_blocks_claimed_holdout(self):
        self.assertEqual(conflict(dict(ego_path=[dict(x=0,y=0),dict(x=10,y=0)],conflict_s=4)),(4.,0.))
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);folder=root/'results/old';folder.mkdir(parents=True)
            c=dict(candidate_id='new',ego_path=[dict(x=0,y=0),dict(x=100,y=0)],conflict_ego_s=40)
            case=root/'candidate.json';case.write_text(json.dumps(c));(folder/'site.json').write_text(json.dumps(c));(folder/'M0_C0_scene.jsonl').write_text('{}\n')
            r=check_history(root,root/'results/current',case)
            self.assertFalse(r['eligible_for_reserved_probe']);self.assertEqual(len(r['near_executed_layouts']),1)

    def test_budget_and_holdout_scope_are_bounded(self):
        p=read(HERE/'RELEASE_PROTOCOL.json')
        self.assertEqual(p['maximal_risk_physical_launches']+p['new_recovery_physical_launches']+p['maximal_heldout_physical_launches']+p['maximal_heldout_live_input_launches'],129)
        self.assertEqual(p['heldout_slots'],1);self.assertEqual(p['old_terminal_reruns'],0)

if __name__=='__main__':unittest.main()
