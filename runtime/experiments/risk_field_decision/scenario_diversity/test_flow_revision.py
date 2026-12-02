import unittest
from unittest.mock import patch
from pathlib import Path
import sys
import tempfile
import os
from types import SimpleNamespace as NS
import interaction_observer as observer
from nominal_servo import command
from route_trigger_fix import project
from occluder_layout import fix


class FlowRevisionTest(unittest.TestCase):
    def test_server_recycle_rejects_other_projects(self):
        from run_pairs import reset_project_server
        with self.assertRaises(RuntimeError):reset_project_server(2000)

    def test_occluder_does_not_pin_the_crossing_actor(self):
        actor=type('DynamicObjectCrossing',(),{})()
        actor.transform=NS(location=NS(x=48.,y=-216.,z=.6))
        actor.transform2=NS(location=NS(x=48.,y=-214.6,z=0.))
        actor._reference_waypoint=NS(transform=NS(get_forward_vector=lambda:NS(x=-1.,y=0.)))
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,DIVERSITY_TRIAL=folder):
            fix([[actor]])
        self.assertAlmostEqual(actor.transform2.location.x,50.5)
        self.assertAlmostEqual(actor.transform2.location.y,-214.6)
        self.assertAlmostEqual(actor.transform.location.x,48.)

    def test_roadside_trigger_projects_locally_and_preserves_height(self):
        route=[[0.,0.,0.],[40.,0.,0.],[80.,0.,0.]]
        station,lateral=project(route,[42.,5.,.6])
        self.assertAlmostEqual(station,42.)
        self.assertAlmostEqual(lateral,(25.+.36)**.5)
        # An overlapping bridge must not capture a ground-level actor.
        route=[[0.,0.,0.],[40.,0.,0.],[40.,0.,8.],[0.,0.,8.]]
        self.assertAlmostEqual(project(route,[20.,1.,.5])[0],20.)
    def test_route_success_is_withheld_until_real_event_and_three_seconds(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'simulation/scenario_runner'))
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
        import py_trees
        behavior=NS(status='RUNNING')
        scenario=NS(scenario=NS(behavior=behavior),config=NS(route_var_name='event'),name='test')
        observer.ROUTE=NS(list_scenarios=[[scenario]])
        observer.SUCCESS.clear();observer.SETTLED_SINCE=None
        clock=NS(elapsed_seconds=10.)
        world=NS(get_snapshot=lambda:NS(timestamp=clock))
        criterion=NS(test_status='RUNNING',list_traffic_events=[],_percentage_route_completed=100.,
            _traffic_event=NS(set_dict=lambda value:None))
        def route_done(obj):
            obj.test_status='SUCCESS';obj.list_traffic_events.append('route_completed')
            return py_trees.common.Status.SUCCESS
        with patch.object(CarlaDataProvider,'get_world',return_value=world):
            self.assertEqual(observer.guard_completion(criterion,route_done),py_trees.common.Status.RUNNING)
            self.assertEqual(criterion.list_traffic_events,[])
            behavior.status='SUCCESS'
            self.assertEqual(observer.guard_completion(criterion,route_done),py_trees.common.Status.RUNNING)
            clock.elapsed_seconds=13.
            self.assertEqual(observer.guard_completion(criterion,route_done),py_trees.common.Status.SUCCESS)
            self.assertEqual(criterion.list_traffic_events,['route_completed'])

    def test_emergency_and_non_l0_controls_are_unchanged(self):
        raw=(.1,0.,1.,{})
        for level in (1,2,3):
            value,changed=command(level,True,5.7,5.,0.,raw)
            self.assertIs(value,raw);self.assertFalse(changed)
        for speed,target,safe,curve in ((5.,0.,True,0.),(5.,3.,True,0.),(5.7,5.,False,0.),(5.7,5.,True,.1)):
            self.assertEqual(command(0,safe,speed,target,curve,raw),(raw,False))

    def test_mild_l0_overspeed_gets_proportional_brake_without_throttle(self):
        for error in (.2,.5,.9):
            value,changed=command(0,True,5.+error,5.,0.,(.1,0.,1.,{}))
            self.assertTrue(changed);self.assertEqual(value[0],.1)
            self.assertEqual(value[1],0.);self.assertGreaterEqual(value[2],.06);self.assertLess(value[2],.17)

    def test_no_target_speed_or_throttle_increase(self):
        for throttle in (.05,.2,.75):
            value,_=command(0,True,4.5,5.,0.,(0.,throttle,0.,{}))
            self.assertLessEqual(value[1],throttle);self.assertEqual(value[2],0.)

    def test_declared_event_must_really_finish_then_settle(self):
        behavior=NS(status='RUNNING')
        scenario=NS(scenario=NS(behavior=behavior),config=NS(route_var_name='event'),name='test')
        observer.ROUTE=NS(list_scenarios=[[scenario]])
        observer.SUCCESS.clear();observer.SETTLED_SINCE=None
        self.assertFalse(observer.state(1.)['ready_to_finish'])
        behavior.status='SUCCESS'
        self.assertFalse(observer.state(2.)['ready_to_finish'])
        behavior.status='RUNNING' # a completed one-shot can wait again
        self.assertFalse(observer.state(4.9)['ready_to_finish'])
        self.assertTrue(observer.state(5.)['ready_to_finish'])


if __name__=='__main__':unittest.main()
