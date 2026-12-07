"""Shared evaluation setup: visible staged actors, no mid-trial destruction.

Actor truth stays in scenario setup/evaluation; nothing is passed to decisions.
"""
import json
import os
from pathlib import Path
import py_trees


def record(event, **values):
    path=Path(os.environ['DIVERSITY_TRIAL'])/'actor_lifecycle.jsonl'
    with path.open('a') as stream:
        stream.write(json.dumps(dict(event=event, **values))+'\n')


def prepare_tree(tree):
    for node in tree.iterate():
        actor=getattr(node,'_actor',None)
        transform=getattr(node,'_transform',None)
        if type(node).__name__=='ActorTransformSetter' and actor is not None and transform is not None:
            before=actor.get_location()
            if actor.is_alive and before.z < transform.location.z-5.:
                actor.set_simulate_physics(False)
                actor.set_transform(transform)
                record('visible_before_trigger',actor_id=actor.id,type=actor.type_id,
                    from_z=before.z,to_xyz=[transform.location.x,transform.location.y,transform.location.z])
    return tree


def install():
    from simulation.scenario_runner.srunner.scenarios import ScenarioClassRegistry
    # Patch the actual classes used by the registry, including imported atomics
    # through either module namespace. Do not patch unrelated CARLA services.
    for cls in set(ScenarioClassRegistry.values()):
        original=cls._create_behavior
        if getattr(original,'_visible_persistent',False):continue
        def wrapped(self,_original=original):
            tree=prepare_tree(_original(self))
            for node in tree.iterate():
                if type(node).__name__=='ActorDestroy':
                    def retain(_node=node):
                        actor=getattr(_node,'_actor',None)
                        if actor is not None and not getattr(_node,'_retained_logged',False):
                            record('deferred_destroy_until_trial_cleanup',actor_id=actor.id,type=actor.type_id)
                            _node._retained_logged=True
                        return py_trees.common.Status.SUCCESS
                    node.update=retain
            return tree
        wrapped._visible_persistent=True
        cls._create_behavior=wrapped
