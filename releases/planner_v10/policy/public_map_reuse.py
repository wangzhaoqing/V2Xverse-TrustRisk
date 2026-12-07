"""Reuse the immutable public CARLA map for one server world episode.

World.get_map repeatedly transfers/parses the same OpenDRIVE data. Positions
and waypoint queries remain live computations; a new world id gets a new map.
No actor state, sensor observation or decision result is cached here.
"""
import threading

import carla

VERSION = 'CARLA_EPISODE_PUBLIC_MAP_REUSE_V1'


def install():
    if getattr(carla.World,'_round_public_map_reuse',False):
        return
    original = carla.World.get_map
    maps = {}
    lock = threading.Lock()
    statistics = dict(hits=0,loads=0)

    def cached(world):
        key = int(world.id)
        if key in maps:
            statistics['hits'] += 1
            return maps[key]
        with lock:
            if key not in maps:
                value = original(world)
                if len(maps)>=4:
                    maps.clear()
                maps[key] = value
                statistics['loads'] += 1
        return maps[key]

    cached.statistics = statistics
    cached.original = original
    carla.World.get_map = cached
    carla.World._round_public_map_reuse = True
