"""Defer serialization of unselected controls, retaining controller arithmetic.

The function body comes from the installed frozen execution controller.
Only the JSON round trip and the unused proof/hash/deepcopy tail are omitted
for internally generated requests. The selected action still runs the full
original controller before execution.
"""
import inspect
import textwrap

from . import execution_control


def _channels_function():
    original = execution_control.compute_control
    source = textwrap.dedent(inspect.getsource(original))
    begin = source.index('    try:\n        recorded = json.loads')
    end = source.index("    if recorded.get('version')", begin)
    source = source[:begin]+'    recorded = request\n'+source[end:]
    end = source.index('    geometry_hash = hashlib.sha256')
    source = source[:end]+'    return dict(steer=steer,throttle=float(throttle),brake=float(brake))\n'
    namespace = dict(original.__globals__)
    exec(compile(source, '<unchanged_controller_numeric_channels>', 'exec'), namespace)
    return namespace['compute_control']


channels = _channels_function()
_builders = {}


def prepare(session, candidate):
    function = session.prepared_control.__func__
    if function not in _builders:
        source = textwrap.dedent(inspect.getsource(function))
        anchor = 'result=compute_control(request)'
        if source.count(anchor) != 1:
            raise ValueError('Unexpected installed prepared-control builder')
        source = source.replace(anchor, 'result=_round_numeric_channels(request)')
        namespace = dict(function.__globals__, _round_numeric_channels=channels)
        exec(compile(source, '<unchanged_prepared_request>', 'exec'), namespace)
        _builders[function] = namespace[function.__name__]
    return _builders[function](session, candidate)
