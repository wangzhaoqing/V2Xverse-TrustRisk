"""Shared evaluation fixture. Actor truth is used only to score passage.

Static scenery must not vanish after a timer. It remains until trial cleanup;
the behavior completes when the ego rear has passed all props along the route.
No lifecycle information is sent to the decision or planning modules.
"""
import json
import os
from pathlib import Path
import numpy as np


def project(route, points):
    route = np.asarray(route, dtype=float)
    points = np.asarray(points, dtype=float)
    delta = np.diff(route, axis=0)
    lengths = np.linalg.norm(delta[:, :2], axis=1)
    fraction = np.clip(np.sum((points[:, None, :2]-route[None, :-1, :2])*
        delta[None, :, :2], axis=-1)/np.maximum(lengths**2, 1e-8), 0., 1.)
    projected = route[None, :-1]+fraction[..., None]*delta[None]
    index = np.argmin(np.sum((projected-points[:, None])**2, axis=-1), axis=-1)
    return np.r_[0., np.cumsum(lengths)][index]+fraction[np.arange(len(points)), index]*lengths[index]


def install():
    import py_trees
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from simulation.scenario_runner.srunner.scenarios import ScenarioClassRegistry

    class PersistentStaticPassage(py_trees.behaviour.Behaviour):
        def __init__(self, scenario):
            super(PersistentStaticPassage, self).__init__('PersistentStaticRearClear')
            self.ego = scenario.ego_vehicles[0]
            self.actors = list(scenario.other_actors)
            self.trial = Path(os.environ['DIVERSITY_TRIAL'])
            self.route = None
            self.target = None
            self.count = 0

        def update(self):
            try:
                return self.observe_passage()
            except Exception:
                import traceback
                (self.trial/'static_fixture_error.txt').write_text(traceback.format_exc())
                return py_trees.common.Status.FAILURE

        def observe_passage(self):
            if self.route is None:
                route = CarlaDataProvider.get_ego_vehicle_route()[0]
                points = []
                for item in route:
                    location = item[0]
                    if hasattr(location, 'location'): location = location.location
                    points.append([location.x, location.y, location.z])
                self.route = np.asarray(points)
                vertices = []
                self.geometry_sources = []
                for actor in self.actors:
                    if hasattr(actor, 'bounding_box'):
                        vertices.extend([[p.x, p.y, p.z] for p in
                            actor.bounding_box.get_world_vertices(actor.get_transform())])
                        self.geometry_sources.append('exposed_actor_bbox')
                    else:
                        # CARLA0.9.10 generic static Actor has no bounding_box.
                        # Use a disclosed clearance beyond its actual origin,
                        # not an invented mesh box. Collision scoring is native.
                        p = actor.get_location()
                        vertices.append([p.x, p.y, p.z])
                        self.geometry_sources.append('prop_origin_plus_ego_length')
                self.target = float(project(self.route, vertices).max())+3.
                if 'prop_origin_plus_ego_length' in self.geometry_sources:
                    self.target += 2.*float(self.ego.bounding_box.extent.x)
            vertices = [[p.x, p.y, p.z] for p in
                self.ego.bounding_box.get_world_vertices(self.ego.get_transform())]
            rear = float(project(self.route, vertices).min())
            alive = [a.id for a in self.actors if a.is_alive]
            complete = rear > self.target and len(alive) == len(self.actors)
            if self.count % 20 == 0 or complete:
                world = self.ego.get_world().get_snapshot()
                row = dict(frame=world.frame, time=GameTime.get_time(),
                    ego_rear_station_m=rear, required_station_m=self.target,
                    live_actor_ids=alive, expected_actor_ids=[a.id for a in self.actors],
                    geometry_sources=self.geometry_sources,
                    complete=complete, cleanup='only at trial teardown',
                    scope='evaluation only; never used by planner')
                with (self.trial/'static_obstacle_lifecycle.jsonl').open('a') as stream:
                    stream.write(json.dumps(row)+'\n')
            self.count += 1
            return py_trees.common.Status.SUCCESS if complete else py_trees.common.Status.RUNNING

    def behavior(self):
        return PersistentStaticPassage(self)

    # Two native static-fixture definitions share the same passage contract.
    # This is test setup, not case-conditioned driving behavior.
    for kind in ('StationaryObjectCrossing', 'ConstructionSetupCrossing'):
        ScenarioClassRegistry[kind]._create_behavior = behavior
