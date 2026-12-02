"""Bind the scripted lead actor's intersection gate to its on-road spawn."""
import json
from pathlib import Path


def install(scenario_class, spawn_attr, trial):
    create = scenario_class._create_behavior

    def create_behavior(scenario):
        tree = create(scenario)
        gates = [node for node in tree.iterate()
                 if type(node).__name__ == 'InTriggerDistanceToNextIntersection']
        if len(gates) != 1:
            raise ValueError('Expected a single lead-intersection condition')
        gate = gates[0]
        start = getattr(scenario, spawn_attr).location
        wp = scenario._map.get_waypoint(start)
        for _ in range(2000):
            if wp.is_intersection:
                break
            choices = wp.next(1.)
            if not choices:
                raise ValueError('Lead vehicle lane has no following junction')
            wp = choices[-1]  # same branch rule as the native condition
        else:
            raise ValueError('No junction within 2 km of on-road actor spawn')
        old = gate._final_location
        gate._final_location = wp.transform.location
        xyz = lambda p: [p.x,p.y,p.z]
        (Path(trial)/'lead_stop_gate.json').write_text(json.dumps(dict(
            initial_native_target=xyz(old), intended_spawn=xyz(start),
            on_road_target=xyz(gate._final_location), threshold_m=gate._distance),
            indent=2)+'\n')
        return tree

    scenario_class._create_behavior = create_behavior
