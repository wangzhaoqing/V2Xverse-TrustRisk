import unittest
from types import SimpleNamespace as Obj

import numpy as np
from risk_field import RiskCloud, Upload
from planning import LongitudinalPolicy


def path(speed, kind='cruise'):
    xy = np.column_stack([np.zeros(10), np.arange(1, 11)*.2*speed])
    return Obj(waypoints=xy, execution_bounds=(xy.copy(), xy.copy()),
               progress_ratio=min(1.,speed/5), moving=speed>0, command_speed=speed,
               profile=Obj(name=kind, kind=kind, comfort_cost=.5 if kind=='stop' else 0.))


def upload(pos, vel=(0.,0.), stamp=10., source='ego', conf=.9):
    return Upload(source, 1, 1, stamp, 0., pos, vel, conf)


def local(*modes, **kwargs):
    return RiskCloud(modes).for_ego(10., np.zeros(2), kwargs.get('yaw',0.),
                                   [path(5).waypoints], 2., 12.)


class FieldTests(unittest.TestCase):
    def test_conflict_time_and_body(self):
        c = path(5)
        crossing = local(upload((5.,-4.),(0.,4.)))
        late = local(upload((5.,-12.),(0.,4.)))
        self.assertGreater(crossing.evaluate(c,.2,(2.,1.))[0], late.evaluate(c,.2,(2.,1.))[0])
        wide = local(upload((5.,2.)))
        self.assertGreater(wide.evaluate(c,.2,(2.,2.))[0], wide.evaluate(c,.2,(2.,.5))[0])

    def test_age_pose_and_roi(self):
        f = local(upload((5.,0.),(1.,0.),9.6), upload((2.,0.),stamp=9.1),
                  upload((1.,0.),stamp=10.2), upload((100.,100.)),
                  upload((5.,25.),(0.,-20.)))
        self.assertEqual(len(f.modes),2)
        np.testing.assert_allclose(f.modes[0]['xy'],[0.,5.4])
        rot = local(upload((0.,8.)), yaw=np.pi/2)
        np.testing.assert_allclose(rot.modes[0]['xy'],[0.,8.], atol=1e-6)

    def test_disagreement_and_duplicate(self):
        a = upload((5.,-3.),(0.,-4.))
        b = upload((5.,-3.),(0.,3.), source='rsu', conf=.3)
        field = local(a,b)
        self.assertEqual(len(set(x['object'] for x in field.modes)),1)
        self.assertGreater(field.evaluate(path(5),.2,(2.,1.))[0],
                           local(a).evaluate(path(5),.2,(2.,1.))[0])
        repeat = local(a, upload(a.xy,a.velocity, source='rsu'))
        self.assertEqual(repeat.evaluate(path(5),.2,(2.,1.)),local(a).evaluate(path(5),.2,(2.,1.)))

    def test_corroboration_requires_fresh_consistent_stationary_vehicles(self):
        from dataclasses import replace
        car = Upload('ego', 1, 0, 10., 0., (6.,3.), (0.,0.), .91, (2.4,1.,0.), 4)
        rsu = replace(car,source='rsu',stamp=9.6,xy=(6.2,3.))
        f = local(car,rsu)
        self.assertTrue(all(m['corroborated_stationary'] for m in f.modes))
        self.assertLess(f.modes[1]['sigma'],local(rsu).modes[0]['sigma'])
        self.assertEqual(len(f.modes),2)
        for a,b in [(car,replace(rsu,velocity=(0.,1.))),
                    (car,replace(rsu,xy=(7.,3.))),
                    (replace(car,label=1),replace(rsu,label=1)),
                    (car,replace(rsu,hits=1)), (car,replace(rsu,stamp=9.5))]:
            self.assertFalse(any(m['corroborated_stationary'] for m in local(a,b).modes))
        obstacle = replace(car,xy=(5.,0.))
        occupied = local(obstacle,replace(obstacle,source='rsu',stamp=9.6))
        self.assertEqual(occupied.evaluate(path(5),.2,(2.,1.),contact_only=True)[1],1.)

    def test_stationary_side_clearance_and_hold_release(self):
        from dataclasses import replace
        car = Upload('ego',1,0,10.,0.,(6.,3.),(0.,0.),.9,(2.4,1.,0.),10)
        rsu = replace(car,source='rsu',stamp=9.6)
        slow,stop = path(.8),path(0.,'stop')
        f = local(car,rsu)
        self.assertTrue(f.slow_corridor_clear(slow,.2,(2.45,1.)))
        self.assertFalse(local(car).slow_corridor_clear(slow,.2,(2.45,1.)))
        self.assertFalse(local(replace(car,xy=(12.,0.)),replace(rsu,xy=(12.,0.))).slow_corridor_clear(slow,.2,(2.45,1.)))
        moving_ped = upload((2.,-2.),(0.,2.))
        self.assertFalse(local(car,rsu,moving_ped).slow_corridor_clear(slow,.2,(2.45,1.)))
        self.assertFalse(f.slow_corridor_clear(path(2.),.2,(2.45,1.)))
        policy = LongitudinalPolicy()
        policy.phase='holding'
        scores=[(slow,.5,.48),(stop,.18,.17)]
        for t,fresh in [(0.,True),(.2,False),(.4,True),(.6,True)]:
            self.assertIs(policy.choose(t,fresh,0.,slow,scores,[slow])[0],stop)
        self.assertEqual(policy.choose(.8,True,0.,slow,scores,[slow]),(slow,'restart'))

    def test_execution_envelope(self):
        c = path(1)
        field = local(upload((9.,0.)))
        risk = field.evaluate(c,.2,(2.,1.))[0]
        c.execution_bounds = (c.waypoints, path(6).waypoints)
        self.assertGreater(field.evaluate(c,.2,(2.,1.))[0],risk)

    def test_crossing_distance_changes_yield_choice(self):
        fast, slow, stop = path(5), path(2), path(0,'stop')
        for distance, expected in [(5.,stop),(8.,slow)]:
            # Same pedestrian moving across the lane, two different conflict locations.
            f = local(upload((distance,-4.), (0.,4.)))
            scored = [(c, *f.evaluate(c,.2,(2.45,1.))) for c in (fast,slow,stop)]
            selected, _ = LongitudinalPolicy().choose(10.,True,3.,fast,scored)
            self.assertIs(selected,expected)

    def test_stop_and_continuous_clear(self):
        policy = LongitudinalPolicy()
        fast,stop = path(5),path(0,'stop')
        chosen = policy.choose(0.,True,4.,fast,[(fast,1.5,.9),(stop,.05,.1)])
        self.assertEqual(chosen,(stop,'yield_stop'))
        slow = path(.8)
        clear = [(fast,.03,.1),(slow,.01,.05),(stop,.01,.05)]
        for t,fresh in [(.2,True),(.4,False),(.6,True),(.6,True),(.8,True)]:
            self.assertEqual(policy.choose(t,fresh,0.,fast,clear)[0],stop)
        self.assertEqual(policy.choose(1.,True,0.,fast,clear),(slow,'restart'))
        for t in (1.2,1.4):
            self.assertEqual(policy.choose(t,True,.55,fast,clear),(slow,'restart_track'))
        self.assertEqual(policy.choose(1.6,True,.55,fast,clear),(fast,'handoff'))

    def test_box_orientation_and_low_confidence(self):
        parked = Upload('ego', 1, 0, 10., 0., (5.,3.4), (0.,0.), .3, (2.5,1.,0.))
        cross = Upload('ego', 1, 0, 10., 0., (5.,3.4), (0.,0.), .3, (2.5,1.,np.pi/2))
        c = path(5)
        self.assertGreater(local(cross).evaluate(c,.2,(2.,1.))[0],
                           local(parked).evaluate(c,.2,(2.,1.))[0])

    def test_native_gates_and_unconfirmed_recovery(self):
        from live_policy import eligible
        c = path(.8)
        c.metrics = Obj(admissible_safe=True,preferred_safe=True)
        c.path = Obj(name='keep', lane_change=False, legal=True)
        c.road_check = {'ok':True}
        c.endpoint_overrun = False
        b = path(1)
        b.metrics = Obj(preferred_safe=True)
        self.assertTrue(eligible(c,b,[c]))
        for target, attribute in [(c.metrics,'admissible_safe'),(c.metrics,'preferred_safe'),
                                  (c.path,'legal')]:
            setattr(target,attribute,False)
            self.assertFalse(eligible(c,b,[c]))
            setattr(target,attribute,True)
        c.road_check['ok'] = False
        self.assertFalse(eligible(c,b,[c]))
        c.road_check['ok'] = True
        c.path.name='keep_recovery'
        self.assertFalse(eligible(c,b,[c]))
        c.path.lane_change=True
        self.assertFalse(eligible(c,c,[c]))

    def test_without_safe_stop_and_low_risk(self):
        c = path(4)
        policy = LongitudinalPolicy()
        self.assertIs(policy.choose(1.,False,1.,c,[])[0],c)
        self.assertIs(policy.choose(1.,True,1.,c,[(c,0.,.05)])[0],c)
        policy.phase = 'holding'
        self.assertEqual(policy.choose(1.2,False,0.,c,[]),(None,'no_safe_hold'))


class AdapterTests(unittest.TestCase):
    def test_field_proposes_stop_and_native_keeps_last_word(self):
        import tempfile
        import json
        from pathlib import Path
        from unittest.mock import patch
        import live_policy
        fast,stop = path(5),path(0,'stop')
        for c, name in [(fast,'keep+cruise'),(stop,'keep+stop')]:
            c.name = name
            c.path = Obj(name='keep', legal=True, lane_change=False)
            c.metrics = Obj(admissible_safe=True, preferred_safe=True)
            c.road_check = {'ok':True}
            c.endpoint_overrun = False
        class StubManager:
            _current_timestamp = 10.
            _current_ego_actor = object()
            planner_dt = .2
            reject = False
            def _ego_extent(self):
                return (2.,1.)
            def _dynamic_stop_distance(self, speed):
                return 10.
            def _lane_change_execution_active(self):
                return False
            _post_bypass_active = False
            def _make_result(self, level,state,mode,reason,selected,*args):
                if self.reject:
                    selected,level,reason = fast,3,'native_final_override'
                return Obj(selected=selected,level=level,reason=reason,
                           command_speed=selected.command_speed,control_mode=mode)
        m = StubManager()
        st = Obj(cloud=RiskCloud([upload((6.,0.))]),origin=np.zeros(2),yaw=0.,
                 policy=LongitudinalPolicy(),stamps={'ego':10.,'rsu':10.},
                 dual_fresh=True,sensor_ms=0.)
        api = Obj(validate_road=lambda *args:{'ok':True},LEVEL_REPLAN=2,STATE_REPLAN='REPLAN',
                  LEVEL_WARNING=1,STATE_WARNING='WARNING')
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(live_policy,'Path',return_value=Path(folder)/'live_policy.py'), \
                 patch.object(live_policy.importlib,'import_module',return_value=api):
                live_policy.attach(Obj(step=1),m,st)
            def tick(level,reason):
                return m._make_result(level,'NORMAL','planner',reason,fast,fast,
                                      [fast,stop],[fast,stop],fast,3.)
            out = tick(0,'l0_safe_planner_owned')
            self.assertIs(out.selected,stop)
            self.assertEqual(out.level,2)
            st.policy.reset()
            # The field distinguishes uncertain proximity to a parked vehicle
            # from predicted physical contact with a confirmed restart.
            fast.path.name = 'keep_recovery'
            st.cloud = RiskCloud([upload((6.,2.3))])
            result = tick(2,'REC_CAND_V5_confirmed_nominal_stall_recovery')
            self.assertIs(result.selected,fast)
            st.cloud = RiskCloud([upload((6.,0.))])
            result = tick(2,'REC_CAND_V5_confirmed_nominal_stall_recovery')
            self.assertIs(result.selected,stop)
            fast.path.name = 'keep'
            st.policy.reset()
            m.reject=True
            out=tick(0,'l0_safe_planner_owned')
            self.assertEqual(out.reason,'native_final_override')
            self.assertEqual(st.policy.phase,'driving')
            m.reject=False
            self.assertIs(tick(3,'native_emergency').selected,fast)
            log = [json.loads(line) for line in (Path(folder)/'risk_decisions.jsonl').read_text().splitlines()]
            self.assertEqual(log[1]['action'],'confirmed_recovery')
            self.assertTrue(log[2]['recovery_contact'])
            self.assertEqual(log[3]['proposed'],stop.name)
            self.assertEqual(log[3]['final'],fast.name)
            self.assertEqual(log[4]['action'],'native_protected')


if __name__ == '__main__':
    unittest.main()
