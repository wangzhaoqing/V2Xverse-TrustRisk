"""Keep the scripted cut-in actor in its approach lane while it catches up."""
from agents.navigation.controller import PIDLateralController


def install(scenario_class):
    create = scenario_class._create_behavior
    spawn = scenario_class._initialize_actors

    def initialize_actors(scenario, config):
        spawn(scenario, config)
        if scenario.other_actors:
            # The actor starts in get_right_lane(). The native tree uses
            # this side name to select the opposite direction for merging.
            scenario._direction = 'right'

    def create_behavior(scenario):
        tree = create(scenario)
        for node in tree.iterate():
            # Scenario wrappers have their own globals. Inspect the actual
            # native node instead of assuming the callable is undecorated.
            if type(node).__name__ == 'AccelerateToCatchUp':
                control = PIDLateralController(node._actor, dt=.05)
                native_update = node.update

                def steer_then_update(node=node, control=control, native_update=native_update):
                    pose = node._actor.get_transform()
                    lane = scenario._map.get_waypoint(pose.location)
                    choices = lane.next(6.)
                    if choices:
                        target = min(choices, key=lambda w: abs(
                            (w.transform.rotation.yaw - lane.transform.rotation.yaw + 180) % 360 - 180))
                        node._control.steer = float(control.run_step(target))
                    return native_update()

                node.update = steer_then_update
        return tree

    scenario_class._initialize_actors = initialize_actors
    scenario_class._create_behavior = create_behavior
