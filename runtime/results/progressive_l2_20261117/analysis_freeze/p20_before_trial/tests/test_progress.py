import unittest
from dataclasses import replace
from test_decision import path, local, upload
from risk_field import Upload
from route_progress import corridor


class ProgressTests(unittest.TestCase):
    def test_public_progress_tracks_until_nominal_handoff_is_stable(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace as Obj
        from unittest.mock import patch
        import route_progress as mod
        nominal,option=path(.1),path(.8)
        for c,name in ((nominal,'keep'),(option,'public_progress')):
            c.name=name;c.path=Obj(name=name);c.metrics=Obj(preferred_safe=True)
        manager=Obj(_current_timestamp=0.,_lane_change_execution_active=lambda:False,_post_bypass_active=False,
            _make_result=lambda level,state,mode,reason,selected,*args:Obj(selected=selected,level=level))
        agent=Obj(step=0,infer=Obj(trust_risk_decision=[manager]),
                  _risk_streams=Obj(policy=Obj(phase='driving'),dual_fresh=True))
        with TemporaryDirectory() as tmp:
            with patch.object(mod,'Path',return_value=Path(tmp)/'route_progress.py'), \
                 patch.object(mod.importlib,'import_module',return_value=Obj(LEVEL_REPLAN=2,STATE_REPLAN='REPLAN')):
                mod.install(agent)
            def tick(speed):
                manager._current_timestamp=agent.step*.2;agent.step+=1
                return manager._make_result(0,'NORMAL','planner','l0_safe_planner_owned',
                    nominal,nominal,[nominal],[nominal],nominal,speed).selected
            with patch.object(mod,'propose',return_value=(option,'clear')):
                tick(0.);tick(0.)
                self.assertIs(tick(0.),option)
                # A momentarily attractive nominal path must not interrupt the
                # first moving tick and recreate the observed stop/start loop.
                nominal.command_speed=3.
                self.assertIs(tick(.6),option)
                self.assertIs(tick(.6),option)
                self.assertIs(tick(.6),nominal)
                self.assertFalse(agent._progress_active)

    def test_shadow_candidate_uses_native_release_pool(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace as Obj
        from unittest.mock import patch
        import route_progress as mod
        slow, option = path(.09), path(.8)
        for c,name in ((slow,'keep'),(option,'public_progress')):
            c.name=name; c.path=Obj(name=name,lane_change=False);c.metrics=Obj(admissible_safe=True)
        stopped=path(0.,'stop');stopped.name='keep+stop'
        def ordinary(pool,baseline,actor):
            moving=[c for c in pool if c.moving]
            return ((moving[0],'non_blocker_keep_only') if moving
                    else (None,'non_blocker_no_keep_candidate'))
        manager=Obj(state='TAKEOVER',_current_ego_speed=0.,_current_timestamp=0.,
                    _lane_change_execution_active=lambda:False,_post_bypass_active=False,
                    _evaluate_all=lambda c,p,ego_actor=None:c,
                    _choose_shadow_moving_candidate=lambda c:(c[0] if c else None,'native'),
                    _choose_safe_candidate=ordinary,
                    release_frames=0,release_signature=None)
        agent=Obj(step=0,infer=Obj(trust_risk_decision=[manager]),_risk_streams=Obj())
        with TemporaryDirectory() as tmp:
            with patch.object(mod,'Path',return_value=Path(tmp)/'route_progress.py'), \
                 patch.object(mod.importlib,'import_module',return_value=Obj()):
                mod.install_shadow(agent)
            with patch.object(mod,'propose',return_value=(option,'clear')):
                for step in range(3):
                    agent.step=step;manager._current_timestamp=step*.2
                    pool=[slow];manager._evaluate_all(pool,[])
                    self.assertEqual(any(option is x for x in pool),step==2)
                self.assertIs(manager._choose_shadow_moving_candidate(pool)[0],option)
                # Native VRU reserve filtering may remove the suggested path.
                self.assertIs(manager._choose_shadow_moving_candidate([slow])[0],slow)
                slow.command_speed=.5
                self.assertIs(manager._choose_shadow_moving_candidate(pool)[0],slow)
                self.assertEqual((manager.state,manager.release_frames,manager.release_signature),
                                 ('TAKEOVER',0,None))
                # After a native release, continue evaluating the route on the
                # next non-emergency tick instead of silently dropping it.
                agent._progress_active=True;manager.state='REPLAN'
                agent.step=3;manager._current_timestamp=.6
                pool=[slow];manager._evaluate_all(pool,[])
                self.assertTrue(any(option is x for x in pool))
                # The preferred tier may contain only a stationary stop and
                # omit a perfectly admissible continuation. Repair only while
                # the public trajectory already owns active recovery.
                self.assertIs(manager._choose_safe_candidate([stopped],slow,None)[0],option)
                agent._progress_active=False
                self.assertIsNone(manager._choose_safe_candidate([stopped],slow,None)[0])
                agent._progress_active=True
            # Losing clearance cancels eligibility immediately.
            with patch.object(mod,'propose',return_value=(None,'input')):
                agent.step=4;manager._current_timestamp=.8
                pool=[slow];manager._evaluate_all(pool,[])
                self.assertFalse(any(option is x for x in pool))

    def test_static_side_vehicle_and_disagreement(self):
        car = Upload('ego', 1, 0, 10., 0., (7., 3.), (0., 0.), .91, (2.4, 1., 0.), 5)
        rsu = replace(car, source='rsu', stamp=9.6)
        def clear(*objects):
            return corridor(local(*objects), path(2.), .2, (2.45,1.))
        self.assertTrue(clear(car, rsu))
        self.assertFalse(clear(car))
        self.assertFalse(clear(car, replace(rsu, stamp=9.2)))
        self.assertFalse(clear(car, replace(rsu, velocity=(0.,2.))))
        self.assertFalse(clear(car, rsu, upload((3.,-2.), (0.,2.))))
        self.assertFalse(clear(replace(car,xy=(8.,0.)),replace(rsu,xy=(8.,0.))))

    def test_final_arbitration_and_protected_levels(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace as Obj
        from unittest.mock import patch
        import route_progress as mod
        orig, option = path(.4), path(1.)
        for c, name in [(orig,'keep'),(option,'public_progress')]:
            c.name=name
            c.path=Obj(name=name)
            c.metrics=Obj(preferred_safe=True)
        calls=[]
        def native(level, state, mode, reason, selected, *args):
            calls.append((level,selected))
            # Native arbitration may always veto the suggestion.
            return Obj(selected=orig,level=level)
        manager=Obj(_make_result=native,_current_timestamp=0.,_lane_change_execution_active=lambda: False,
                    _post_bypass_active=False)
        agent=Obj(infer=Obj(trust_risk_decision=[manager]),_risk_streams=Obj(policy=Obj(phase='driving')),step=0)
        def tick(level=2,reason='l2_safe_replan:non_blocker_keep_only'):
            manager._current_timestamp=agent.step*.2
            manager._make_result(level,'','','{}'.format(reason),orig,orig,[orig],[orig],orig,.2)
            agent.step += 1
        with TemporaryDirectory() as tmp:
            with patch.object(mod,'Path',return_value=Path(tmp)/'route_progress.py'), \
                 patch.object(mod.importlib,'import_module',return_value=Obj(LEVEL_REPLAN=2,STATE_REPLAN='REPLAN')):
                mod.install(agent)
            with patch.object(mod,'propose',return_value=(option,'clear')) as proposal:
                tick();tick()
                self.assertEqual(calls[-1],(2,orig))
                tick()
                self.assertEqual(calls[-1],(2,option))
                option.metrics.preferred_safe=False
                tick()
                self.assertEqual(calls[-1],(2,orig))
                tick(3,'emergency')
                self.assertEqual(calls[-1],(3,orig))
                self.assertEqual(proposal.call_count,4)
            import json
            evidence=[json.loads(line) for line in (Path(tmp)/'route_progress.jsonl').read_text().splitlines()]
            self.assertEqual(evidence[2]['proposed'],'public_progress')
            self.assertEqual(evidence[2]['final'],'keep')
