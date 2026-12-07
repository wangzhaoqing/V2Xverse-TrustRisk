"""Observe actual scenario construction while executing the project evaluator."""
import json
import hashlib
import inspect
import os
from pathlib import Path
import runpy
import sys
import textwrap
import faulthandler
import subprocess
import time
import random as fixture_python_random
import numpy as fixture_numpy

faulthandler.enable()


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT),str(ROOT/'simulation/leaderboard'),str(ROOT/'simulation/leaderboard/leaderboard'),
               str(ROOT/'simulation/scenario_runner'),str(ROOT/'experiments/risk_field_decision')]
from leaderboard.scenarios.route_scenario import RouteScenario
from simulation.scenario_runner.srunner.scenarios import ScenarioClassRegistry
from leaderboard.scenarios.scenario_manager import ScenarioManager
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

if os.environ.get('V2X_EVALUATE_NO_RENDER') == '1':
    from lidar_render_pipeline import install as install_lidar_render_pipeline
    install_lidar_render_pipeline()

load_scenario = ScenarioManager.load_scenario


def recording_clock(manager,*args,**kwargs):
    snapshot=CarlaDataProvider.get_world().get_snapshot()
    (Path(os.environ['DIVERSITY_TRIAL'])/'recording_clock.json').write_text(json.dumps(dict(
        world_frame=snapshot.frame,time=snapshot.timestamp.elapsed_seconds,dt=snapshot.timestamp.delta_seconds)))
    result = load_scenario(manager,*args,**kwargs)
    if os.environ.get('V2X_ROUND_STOP_COLLISION') == '1':
        count = 0
        for scenario in manager.scenario:
            for criterion in scenario.get_criteria():
                if type(criterion).__name__ == 'CollisionTest':
                    criterion._terminate_on_failure = True
                    count += 1
        (Path(os.environ['DIVERSITY_TRIAL'])/'evaluation_stop_rule.json').write_text(json.dumps(dict(
            first_collision_ends_native_trial=True,collision_criteria=count,
            native_scoring_unchanged=True,applied_to_both_methods=True),indent=2)+'\n')
    return result


ScenarioManager.load_scenario=recording_clock


def timed_world_tick(world, timeout):
    started=time.perf_counter()
    frame=world.tick(timeout)
    with (Path(os.environ['DIVERSITY_TRIAL'])/'world_tick_timing.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(frame=frame,wall_s=time.perf_counter()-started))+'\n')
    return frame


tick_source=textwrap.dedent(inspect.getsource(ScenarioManager._tick_scenario))
tick_anchor='CarlaDataProvider.get_world().tick(self._timeout)'
assert tick_source.count(tick_anchor)==1
tick_globals=dict(ScenarioManager._tick_scenario.__globals__,timed_world_tick=timed_world_tick)
exec(compile(tick_source.replace(tick_anchor,'timed_world_tick(CarlaDataProvider.get_world(), self._timeout)'),
    '<profile_native_world_tick>','exec'),tick_globals)
ScenarioManager._tick_scenario=tick_globals['_tick_scenario']
observed_tick=ScenarioManager._tick_scenario


def interaction_tick(manager,timestamp):
    before=CarlaDataProvider.get_world().get_snapshot()
    result=observed_tick(manager,timestamp)
    import interaction_observer
    interaction_observer.observe(before.frame,before.timestamp.elapsed_seconds)
    return result


ScenarioManager._tick_scenario=interaction_tick
if os.environ.get('DIVERSITY_COMPLETE_INTERACTION')=='1':
    from route_trigger_fix import install as install_trigger_projection
    install_trigger_projection()
    from srunner.scenariomanager.scenarioatomics.atomic_criteria import RouteCompletionTest
    import interaction_observer
    original_completion=RouteCompletionTest.update
    RouteCompletionTest.update=lambda criterion:interaction_observer.guard_completion(criterion,original_completion)

# Apply compatibility fixes only to the classes loaded by this trial wrapper.
opposite = ScenarioClassRegistry['ManeuverOppositeDirection']
opposite_init = opposite.__init__


def opposite_parameters(self, *args, **kwargs):
    parameters = kwargs.get('scenario_parameter')
    if parameters is not None:
        kwargs['scenario_parameter'] = {
            '_'+key.lstrip('_'): value for key,value in parameters.items() if key!='proportion'}
    return opposite_init(self,*args,**kwargs)


opposite.__init__ = opposite_parameters
cut_in = ScenarioClassRegistry['CutIn']
source = textwrap.dedent(inspect.getsource(cut_in._initialize_actors))
anchor = '        waypoint = wp_next'
assert source.count(anchor)==1
changed = source.replace(anchor,anchor+'\n        vehicle_waypoint = wp_next')
location_anchor = '        vehicle_waypoint, _ = get_location_previous_from_wp(waypoint,self._catch_distance)'
assert changed.count(location_anchor)==1
changed = changed.replace(location_anchor,location_anchor+
    '\n        if not hasattr(vehicle_waypoint, "transform"):\n'
    '            vehicle_waypoint = self._map.get_waypoint(vehicle_waypoint)')
namespace = dict(cut_in._initialize_actors.__globals__)
exec(compile(changed,'<isolated_cut_in_spawn_fix>','exec'),namespace)
cut_in._initialize_actors = namespace['_initialize_actors']
if os.environ.get('DIVERSITY_LEAD_STOP_GATE') == '1':
    from follow_fixture import install as install_lead_stop_gate
    for kind, spawn_attr in [('FollowLeadingVehicle', '_other_actor_transform'),
                             ('FollowLeadingVehicleWithObstacle', '_first_actor_transform')]:
        install_lead_stop_gate(ScenarioClassRegistry[kind], spawn_attr, os.environ['DIVERSITY_TRIAL'])
if os.environ.get('DIVERSITY_CUTIN_LANE_CONTROL') == '1':
    from cutin_fixture import install as install_cutin_lane_control
    install_cutin_lane_control(cut_in)

(Path(os.environ['DIVERSITY_TRIAL'])/'adapter_identity.json').write_text(json.dumps(dict(
    cut_in_original_sha256=hashlib.sha256(source.encode()).hexdigest(),
    cut_in_corrected_sha256=hashlib.sha256(changed.encode()).hexdigest(),
    opposite_parameter_mapping='preset keys mapped to constructor underscore names'),indent=2)+'\n')

original = RouteScenario._build_scenario_parameter_instances
video = None
route_init = RouteScenario.__init__


def observed_route(self,*args,**kwargs):
    global video
    # The evaluator's wildcard import shadows standard-library random with
    # numpy.random. Seed both explicitly at actual fixture construction.
    seed = int(os.environ.get('V2X_TRIAL_SEED','2000'))
    fixture_python_random.seed(seed)
    fixture_numpy.random.seed(seed)
    CarlaDataProvider.set_random_seed(seed)
    world = CarlaDataProvider.get_world()
    pedestrian_seed = hasattr(world,'set_pedestrians_seed')
    if pedestrian_seed:
        world.set_pedestrians_seed(seed)
    (Path(os.environ['DIVERSITY_TRIAL'])/'fixture_rng_identity.json').write_text(json.dumps(dict(
        seed=seed,python_random_seeded=True,numpy_random_seeded=True,provider_rng_seeded=True,
        pedestrian_navigation_seeded=pedestrian_seed,
        entry='actual RouteScenario construction; same for both methods'),indent=2)+'\n')
    route_init(self,*args,**kwargs)
    import interaction_observer
    interaction_observer.register(self)
    hero = self.ego_vehicles[0]
    folder = Path(os.environ['DIVERSITY_TRIAL'])
    if os.environ.get('V2X_EVALUATE_NO_RENDER') == '1':
        world = CarlaDataProvider.get_world()
        settings = world.get_settings()
        settings.no_rendering_mode = True
        world.apply_settings(settings)
        (folder/'rendering_mode.json').write_text(json.dumps(dict(
            mode='LiDAR native evaluation + independent High720P recorder replay',
            no_rendering_mode=True, model_camera_inputs=False,
            disabled_display_cameras='ego FAST_EVAL RGB; RSU RGB is None',
            physics_dt=settings.fixed_delta_seconds),indent=2)+'\n')
        return
    output = (folder/'video_worker.log').open('a')
    environment = dict(os.environ,SDL_VIDEODRIVER='dummy',SDL_AUDIODRIVER='dummy')
    video = subprocess.Popen([sys.executable,'-u',str(HERE/'live_video.py'),
        str(hero.id),str(folder)],env=environment,stdout=output,stderr=subprocess.STDOUT)
    output.close()
sampling = textwrap.dedent(inspect.getsource(RouteScenario._scenario_sampling))
first_skip = "            if selected_scenario['name'] == 'Scenario3':\n                return None"
later_skip = "            if selected_scenario['name'] == 'Scenario3' and self.route_scenario_dic[selected_scenario['name']]!=5:\n                return None"
assert sampling.count(first_skip)==1 and sampling.count(later_skip)==1
sampling = sampling.replace(first_skip,'            pass').replace(later_skip,'            pass')
sampling_globals = dict(RouteScenario._scenario_sampling.__globals__)
exec(compile(sampling,'<single_event_sampling>','exec'),sampling_globals)
RouteScenario._scenario_sampling = sampling_globals['_scenario_sampling']


def observed_build(self, *args, **kwargs):
    scenarios = original(self,*args,**kwargs)
    if os.environ.get('DIVERSITY_COMPLETE_INTERACTION')=='1':
        from occluder_layout import fix as fix_occluder_layout
        fix_occluder_layout(scenarios)
    classes = [[dict(name=type(scenario).__name__,actors=[
        dict(id=actor.id,type=actor.type_id) for actor in scenario.other_actors])
        for scenario in group] for group in scenarios]
    (Path(os.environ['DIVERSITY_TRIAL'])/'scenario_instantiation.json').write_text(
        json.dumps(classes,indent=2)+'\n')
    if any(type(scenario).__name__=='CutIn' and not scenario.other_actors
           for group in scenarios for scenario in group):
        raise RuntimeError('Configured CutIn produced no interacting vehicle')
    return scenarios


RouteScenario._build_scenario_parameter_instances = observed_build
RouteScenario.__init__ = observed_route
try:
    runpy.run_path(str(ROOT/'simulation/leaderboard/leaderboard/leaderboard_evaluator_parameter.py'),run_name='__main__')
finally:
    if video is not None:
        video.terminate()
        try:
            video.wait(timeout=20)
        except subprocess.TimeoutExpired:
            video.kill()
            video.wait()
