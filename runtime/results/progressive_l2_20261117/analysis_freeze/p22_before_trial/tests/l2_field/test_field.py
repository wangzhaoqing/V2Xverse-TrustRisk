import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import numpy as np

from .field import OccupancyField, assemble, oriented_extent
from .planner import offset_path, search
from .viewer import Frames
from .online import ordinary


def actor(xy, sigma=.35):
    return dict(xy=xy, extent=[.5,.3], yaw=0., sigma=[sigma]*len(xy), confidence=.9)


def candidate(xy, name='keep', speed=2.):
    return NS(name=name, waypoints=xy, execution_bounds=[xy,xy], moving=True, command_speed=speed,
              metrics=NS(admissible_safe=True, preferred_safe=True), endpoint_overrun=False,
              road_check={'ok':True}, path=NS(name=name))


class FieldTests(unittest.TestCase):
    def test_future_and_duplicate_sensor_reports(self):
        tr = actor([[4.,6.],[3.,5.],[0.,4.]])
        field = OccupancyField([tr],.2)
        self.assertLess(field.query(0.,4.,0.),.001)
        self.assertEqual(field.query(0.,4.,.4),1.)
        self.assertEqual(field.query(1.5,4.5,.3),1.)
        self.assertEqual(field.query(1.,4.,.4), OccupancyField([tr,tr],.2).query(1.,4.,.4))
        with self.assertRaises(ValueError):
            field.query(1.,4.,.5)

    def test_box_heading_and_sigma(self):
        polygon=np.array([[-2.,-.4],[-2.,.4],[2.,.4],[2.,-.4]])
        extent,yaw=oriented_extent(polygon)
        np.testing.assert_allclose(extent,[2.,.4])
        self.assertAlmostEqual(abs(np.sin(yaw)),1.)
        tr=actor([[0.,0.],[0.,0.]])
        tr.update(extent=extent,yaw=yaw)
        field=OccupancyField([tr],.2)
        self.assertEqual(field.query(1.8,0.,.1),1.)
        self.assertLess(field.query(0.,1.8,.1),.02)
        with self.assertRaises(ValueError):
            oriented_extent(np.zeros((4,2)))
        with self.assertRaises(ValueError):
            OccupancyField([dict(tr,sigma=[float('nan'),.2])],.2)

    def test_wider_execution_bound_hits(self):
        path=np.array([[0.,y] for y in range(1,11)])
        tr=actor([[3.,8.]]*11)
        c=candidate(path)
        field=OccupancyField([tr],.2)
        self.assertLess(field.score(c,.2,(1.,.5))[1],.1)
        c.execution_bounds=[path,path+np.array([2.5,0.])]
        self.assertEqual(field.score(c,.2,(1.,.5))[1],1.)

    def test_original_predictor_and_source_ttl(self):
        from risk_field import RiskCloud, Upload
        pred=NS(positions=np.array([[1.,4.],[2.,3.]]),sigma=np.array([.35,.6]),metadata={},
                source='perception_cv',track_id=27,label=1,confidence=.9,age=.2)
        manager=NS(_current_timestamp=2.,_current_ego_speed=1.,_current_ego_actor=None,
                   _physical_predictions=[pred],_dynamic_stop_distance=lambda _:3.,
                   _prediction_positions=lambda p:p.positions,_current_position=lambda *a:([0.,5.],{}),
                   _extent=lambda p:([.5,.3],0.))
        uploads=[Upload('ego',1,1,2.,0.,(4.,1.),(0.,0.),.9),Upload('rsu',1,1,1.,0.,(4.,1.),(0.,0.),.9)]
        field=assemble(manager,NS(cloud=RiskCloud(uploads),origin=np.zeros(2),yaw=0.),
                       np.array([[0.,4.]]),.2,2,0.,NS(_tracks={}))
        self.assertEqual([t['source'] for t in field.tracks],['fused','ego'])
        np.testing.assert_allclose(field.tracks[0]['xy'][1:],pred.positions)
        with self.assertRaises(ValueError):
            assemble(manager,NS(cloud=RiskCloud(uploads),origin=np.zeros(2),yaw=0.),
                     np.array([[0.,4.]]),.2,3,0.,NS(_tracks={}))

    def test_lattice_avoids_object_and_rejects_illegal_shapes(self):
        route=np.array([[0.,v] for v in np.linspace(.8,8.,10)])
        base=candidate(route)
        tr=actor([[.55,7.7]]*11)
        tr.update(extent=[.2,.2])
        def combine(path, profile):
            return candidate(path.points, path.name)
        manager=NS(planner_dt=.2,_ego_extent=lambda:(.5,.4),_combine_path_profile=combine,
                   _physical_predictions=[],_current_ego_actor=object(),_candidate_cost=lambda c:0.,
                   _evaluate_candidate=lambda *a:None)
        module=NS(PathCandidate=lambda name,pts,**kw:NS(name=name,points=pts),MotionProfile=lambda *a:NS(),
                  validate_road=lambda *a:{'ok':True})
        field=OccupancyField([tr],.2)
        chosen,shift,inc,records=search(field,manager,module,route,base,0.)
        self.assertEqual(inc['peak'],1.)
        self.assertLess(shift,0.)
        self.assertEqual(len(records),10)
        self.assertLess(field.score(chosen,.2,(.5,.4))[1],1.)
        module.validate_road=lambda *a:{'ok':False}
        self.assertIsNone(search(field,manager,module,route,base,0.)[0])

    def test_centerline_and_protected_maneuver(self):
        route=np.array([[0.,v] for v in np.linspace(.8,8.,10)])
        np.testing.assert_allclose(offset_path(route,0.),route)
        self.assertLess(offset_path(route,.85)[0,0],.03)
        self.assertAlmostEqual(offset_path(route,.85)[-1,0],.85)
        manager=NS(_lane_change_execution_active=lambda:False,_post_bypass_active=False)
        self.assertFalse(ordinary(manager,candidate(route),'side_vru_reserve'))
        self.assertTrue(ordinary(manager,candidate(route),'l2_safe_replan:non_blocker_keep_only'))

    def test_viewer_follow_partial_line_exit_and_replay(self):
        with TemporaryDirectory() as folder:
            directory=Path(folder)
            frames=Frames(directory)
            self.assertIsNone(frames.get('live',0.))
            path=directory/'field_frames.jsonl'
            row=dict(level=2,field_built=True,tracks=[actor([[0.,0.],[1.,0.]])],dt=.2,horizon=.2)
            payload=json.dumps(row)
            path.write_text(payload[:10])
            self.assertIsNone(frames.get('live',0.))
            with path.open('a') as stream:
                stream.write(payload[10:]+'\n'+json.dumps(dict(level=3,field_built=False))+'\n')
            self.assertNotIn('heat',frames.get('live',0.))
            self.assertEqual(frames.get('l2',.1)['heat']['t'],.1)
            self.assertEqual(frames.get('0',1.)['heat']['t'],.2)

    def test_native_arbitration_levels_and_final_veto(self):
        from unittest.mock import Mock, patch
        import sys
        from types import ModuleType
        from .staging import stage
        # Execute the exact method staged for CARLA, with only its four constants substituted.
        parent = 'team_code.trustrisk.multilevel_decision'
        constants = ModuleType(parent)
        constants.LEVEL_REPLAN, constants.STATE_REPLAN = 2,'REPLAN'
        constants.LEVEL_TAKEOVER, constants.STATE_TAKEOVER = 3,'TAKEOVER'
        with TemporaryDirectory() as directory, patch.dict(sys.modules,{parent:constants}):
            dest=Path(directory)
            stage(Path(__file__).resolve().parents[3],dest)
            ns={}
            exec((dest/'native_result.py').read_text(),ns)
        make=ns['_make_result']
        path=np.array([[0.,1.],[0.,2.]])
        incumbent=candidate(path)
        incumbent.path.points=path
        incumbent.path.lane_change=False
        manager=NS(_follow_candidate=None,_lane_change_execution_active=lambda:False,
                   _post_bypass_active=False,_confirmed_blocker=None,_route_recovery=None,_nominal_steer=0.,
                   _physical_predictions=[],_current_ego_actor=None,_paused_since=None,
                   planner_dt=.2,_motion_timestamp=lambda:1.,_evaluate_candidate=lambda c,*args:c,
                   _emergency_stop_candidate=lambda *args:incumbent,_base__make_result=lambda *args:NS(level=args[0]),
                   l2_field_plan=Mock(return_value=None))
        for level in (0,1,2,3):
            result=make(manager,level,'state','planner','native',incumbent,incumbent,[],[],None,1.)
            self.assertEqual(result.level,level)
        self.assertEqual(manager.l2_field_plan.call_count,1)
        incumbent.metrics.admissible_safe=False
        self.assertEqual(make(manager,2,'REPLAN','planner','unsafe',incumbent,incumbent,[],[],None,1.).level,3)
        self.assertEqual(manager.l2_field_plan.call_count,1)
        incumbent.metrics.admissible_safe=True
        alternative=candidate(path,name='field_+0.45')
        alternative.path.lane_change=False
        alternative.metrics.admissible_safe=False
        manager.l2_field_plan.return_value=(alternative,'recommended_trajectory','l2_field_selected')
        manager._base__make_result=lambda level,state,mode,reason,c,*rest:NS(level=level,selected=c)
        reverted=make(manager,2,'REPLAN','planner','native',incumbent,incumbent,[],[],None,1.)
        self.assertIs(reverted.selected,incumbent)
        alternative.metrics.admissible_safe=True
        taken=make(manager,2,'REPLAN','planner','native',incumbent,incumbent,[],[],None,1.)
        self.assertIs(taken.selected,alternative)
        self.assertEqual(taken.lateral_authority,'trustrisk')

    def test_source_loss_signal_and_failed_stop_fallback(self):
        from unittest.mock import Mock, patch
        from .online import Session
        route=np.column_stack((np.zeros(10),np.linspace(.8,8.,10)))
        selected=candidate(route)
        selected.path.points=route
        actor=NS(is_at_traffic_light=lambda:False,get_traffic_light_state=lambda:'Red')
        stop=candidate(route,name='stop',speed=0.)
        emergency=candidate(route,name='emergency',speed=0.)
        manager=NS(_current_ego_actor=actor,_physical_predictions=[object()],_current_timestamp=1.,
                   _lane_change_execution_active=lambda:False,_post_bypass_active=False,
                   planner_dt=.2,prediction_dt=.2,_ego_extent=lambda:(2.,1.),
                   _controlled_stop_candidate=Mock(return_value=stop),
                   _emergency_stop_candidate=Mock(return_value=emergency))
        ref=Session.__new__(Session)
        ref.manager=manager
        ref.agent=NS(step=4,_tr_recovery_route_path=lambda _:route,
                     infer=NS(trust_risk_runtime=[NS(tracker=None)]))
        ref.previous=0.
        ref.module=NS(validate_road=lambda *a:{'ok':False})
        ref.streams=NS(stamps={'ego':1.},dual_fresh=False)
        ref.batch=(4,1)
        args='recommended_trajectory','l2_safe_replan:non_blocker_keep_only',selected,selected
        with patch('l2_field.online.assemble',return_value=NS(tracks=[],score=lambda *a:(0.,0.))), \
             patch('l2_field.online.search', return_value=(None,0.,{'peak':1.},[])) as searched:
            self.assertIsNone(ref.plan(*args))
            self.assertEqual(ref.frame['gate'],'cooperative_input_unavailable')
            ref.streams.dual_fresh=True
            ref.streams.stamps['rsu']=.6
            ref.batch=(4,2)
            actor.is_at_traffic_light=lambda:True
            self.assertIsNone(ref.plan(*args))
            self.assertEqual(ref.frame['gate'],'traffic_signal')
            searched.assert_not_called()
            actor.is_at_traffic_light=lambda:False
            self.assertIs(ref.plan(*args)[0],emergency)
            self.assertEqual(ref.frame['gate'],'field_emergency')
            ref.module.validate_road=lambda *a:{'ok':True}
            self.assertIs(ref.plan(*args)[0],stop)
            self.assertEqual(ref.frame['gate'],'field_stop')
        ref.batch=(4,1)
        ref.streams.dual_fresh=False
        def score(c,*args):
            return (1.,1.) if c is selected else (0.,0.)
        with patch('l2_field.online.assemble',return_value=NS(tracks=[],score=score)):
            self.assertIs(ref.plan(*args)[0],stop)
            self.assertEqual(ref.frame['stop_trigger'],'cooperative_input_unavailable')
