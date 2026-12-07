"""Reuse target-only interpolation within one immutable field evaluation."""
from functools import wraps
from pathlib import Path
import shutil
import threading

_context = threading.local()


def field_cache(function):
    @wraps(function)
    def run(field,*args,**kwargs):
        previous = getattr(_context,'value',None)
        cache = getattr(field,'_round_forecast_cache',None)
        if cache is None:
            cache = dict(targets={},arrays={},positions={},target_hits=0,interpolation_hits=0)
            field._round_forecast_cache = cache
        _context.value = cache
        try:
            return function(field,*args,**kwargs)
        finally:
            _context.value = previous
    return run


def target_cache(function):
    @wraps(function)
    def run(track,dt):
        cache = getattr(_context,'value',None)
        if cache is None:
            return function(track,dt)
        key = (id(track),float(dt))
        if key in cache['targets']:
            cache['target_hits'] += 1
            return cache['targets'][key]
        target = function(track,dt)
        cache['targets'][key] = target
        cache['arrays'][id(target['xy'])] = target['xy']
        return target
    return run


def interpolation_cache(function):
    @wraps(function)
    def run(nodes,knots,t):
        cache = getattr(_context,'value',None)
        if cache is None or id(nodes) not in cache['arrays']:
            return function(nodes,knots,t)
        key = (id(nodes),id(knots),float(t))
        if key in cache['positions']:
            cache['interpolation_hits'] += 1
            return cache['positions'][key]
        value = function(nodes,knots,t)
        cache['positions'][key] = value
        return value
    return run


def stage(folder):
    folder = Path(folder)
    package = folder/'l2_field'
    shutil.copyfile(str(Path(__file__)),str(package/'forecast_cache.py'))
    path = package/'contact.py'
    source = path.read_text()
    imports = 'from .scalar_sat import box_gap'
    if source.count(imports) != 1:
        raise ValueError('Unexpected contact imports')
    source = source.replace(imports,imports+'\nfrom .forecast_cache import field_cache, target_cache, interpolation_cache')
    for function,decorator in (('_at','interpolation_cache'),('_track','target_cache'),('continuous_contact','field_cache')):
        anchor = '\ndef '+function+'('
        if source.count(anchor) != 1:
            raise ValueError('Unexpected contact function '+function)
        source = source.replace(anchor,'\n@'+decorator+anchor)
    compile(source,str(path),'exec')
    path.write_text(source)
