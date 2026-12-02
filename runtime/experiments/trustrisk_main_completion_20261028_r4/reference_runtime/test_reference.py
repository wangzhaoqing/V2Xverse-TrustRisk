import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from information_gate import Gate,ObservationReader
from reference_review import prefix_comparison,equal
from witness_driver import Driver
from run_reference import schedule
from qualification import read
from types import SimpleNamespace
from reference_surface import body

HERE=Path(__file__).resolve().parent


def row(frame,time,move=True):
    state=dict(x=0.,y=0.,yaw=0.,speed=1.,ex=1.,ey=.5,transform=dict(x=0.,y=0.,z=0.))
    return dict(frame=frame,t=time,elapsed=time,target_motion_commanded=move,staging=False,
                ego=state,target=dict(state),ego_s=0.,target_s=0.,target_control={})


def observation(frame,time):
    return dict(context=dict(frame=frame,world_time=time,step=frame,ego_pose=dict(x=0.,y=0.)),nonfinite_paths=[])


class GateTests(unittest.TestCase):
    def test_two_real_observations_required_not_held_ticks(self):
        g=Gate()
        with patch('information_gate.associate',return_value=dict(unambiguous=True,matches=[{}],box_count=1)):
            self.assertFalse(g.advance(row(1,0),observation(1,0))['open'])
            self.assertFalse(g.advance(row(2,.05))['open'])
            self.assertFalse(g.advance(row(3,.1))['open'])
            self.assertTrue(g.advance(row(4,.15),observation(4,.15))['open'])
            self.assertEqual(g.opened['frame'],4)

    def test_waiting_target_does_not_open_gate(self):
        g=Gate()
        with patch('information_gate.associate',return_value=dict(unambiguous=True,matches=[{}],box_count=1)):
            for i in range(4):self.assertFalse(g.advance(row(i,i*.05,False),observation(i,i*.05))['open'])

    def test_ambiguity_breaks_confirmation(self):
        g=Gate()
        with patch('information_gate.associate',side_effect=[dict(unambiguous=x,matches=[],box_count=1) for x in [True,False,True,True]]):
            for i in range(4):self.assertEqual(g.advance(row(i,i*.05),observation(i,i*.05))['open'],i==3)

    def test_long_inference_gap_does_not_confirm(self):
        g=Gate()
        with patch('information_gate.associate',return_value=dict(unambiguous=True,matches=[{}],box_count=1)):
            for i in range(8):g.advance(row(i,i*.05),observation(i,i*.05) if i in (0,7) else None)
            self.assertIsNone(g.opened)

    def test_stale_pose_frame_and_nonfinite_rejected(self):
        for field in ['frame','pose','nonfinite']:
            o=observation(1,0.)
            if field=='frame':o['context']['frame']=0
            if field=='pose':o['context']['ego_pose']['x']=1.
            if field=='nonfinite':o['nonfinite_paths']=['bad']
            with self.assertRaises(ValueError):Gate().advance(row(1,0.),o)

    def test_duplicate_inference_and_world_gap_rejected(self):
        g=Gate();g.advance(row(1,0.))
        with self.assertRaises(ValueError):g.advance(row(3,.1))
        g=Gate()
        with patch('information_gate.associate',return_value=dict(unambiguous=True,matches=[{}],box_count=1)):
            g.advance(row(1,0.),observation(1,0.))
            o=observation(2,.05);o['context']['step']=1
            with self.assertRaises(ValueError):g.advance(row(2,.05),o)

    def test_reader_never_reuses_or_skips_new_records(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'perception.jsonl';reader=ObservationReader(p)
            self.assertIsNone(reader.current('HELD_PREVIOUS'))
            with self.assertRaises(ValueError):reader.current('METHOD')
            p.write_text('{"a":1}\n');self.assertEqual(reader.current('METHOD'),dict(a=1))
            self.assertIsNone(reader.current('HELD_PREVIOUS'))
            with self.assertRaises(ValueError):reader.current('METHOD')
            with p.open('a') as f:f.write('{}\n{}\n')
            with self.assertRaises(ValueError):reader.current('METHOD')


class ReferenceTests(unittest.TestCase):
    def test_body_composes_actor_and_bounding_box_offset(self):
        actor_matrix=[[0.,-1.,0.,10.],[1.,0.,0.,20.],[0.,0.,1.,1.],[0.,0.,0.,1.]]
        box_matrix=[[1.,0.,0.,2.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]
        box=SimpleNamespace(location=None,rotation=None,extent=SimpleNamespace(x=1.,y=.5,z=.25))
        actor=SimpleNamespace(bounding_box=box,get_transform=lambda:SimpleNamespace(get_matrix=lambda:actor_matrix))
        carla=SimpleNamespace(Transform=lambda *args:SimpleNamespace(get_matrix=lambda:box_matrix))
        vertices,samples=body(actor,carla)
        self.assertEqual(len(vertices),8);self.assertEqual(len(samples),9)
        self.assertAlmostEqual(sum(p['x'] for p in vertices)/8,10.)
        self.assertAlmostEqual(sum(p['y'] for p in vertices)/8,22.)
        self.assertAlmostEqual(samples[4]['z'],.75)

    def test_70_cells_all_families_in_first_ten(self):
        jobs=schedule(read(HERE/'PHYSICAL_POOL_50.json'))
        self.assertEqual(len(jobs),70);self.assertEqual(len(set(jobs)),70)
        self.assertEqual({c.split('_')[0] for c,_ in jobs[:10]}, {'GHO','ULT','IVI','CUT','RTV'})

    def test_no_gt_reference_action_before_gate_for_all_families(self):
        for cid in ['GHO_Q02','ULT_Q07','IVI_Q01','CUT_Q01','RTV_Q04']:
            case=read(HERE/'cases'/(cid+'.json'));a,b=Driver(case),Driver(case)
            r=row(1,0.);r['ego'].update(case['ego_path'][0]);r['ego']['transform']=dict(case['ego_path'][0])
            changed=copy.deepcopy(r);changed['target'].update(x=100000.,y=-100000.)
            with patch('witness_driver.reference_action',side_effect=AssertionError('Early privileged action')):
                ca,ia=a.command(r);cb,ib=b.command(changed)
            self.assertEqual(ca,cb);self.assertFalse(ia['reference_target_input_used'])

    def test_reference_only_after_confirmation_and_staging(self):
        case=read(HERE/'cases/GHO_Q02.json');d=Driver(case)
        with patch('information_gate.associate',return_value=dict(unambiguous=True,matches=[{}],box_count=1)),patch('witness_driver.reference_action',return_value=(0.,True,'TEST')) as ref:
            for i in range(3):
                r=row(i,i*.05);r['staging']=i<2
                _,info=d.command(r,observation(i,i*.05));self.assertEqual(info['reference_target_input_used'],i==2)
            self.assertEqual(ref.call_count,1)

    def test_prefix_missing_or_changed_not_passed(self):
        a=row(1,.05);b=copy.deepcopy(a);b['ego']['x']=1.
        self.assertFalse(prefix_comparison([a],[b],2)['compatible_position_prefix'])
        self.assertFalse(prefix_comparison([a],[],2)['compatible_position_prefix'])
        self.assertTrue(prefix_comparison([a],[a],2)['compatible_position_prefix'])
        self.assertFalse(equal(float('nan'),float('nan')))


if __name__=='__main__':unittest.main()
