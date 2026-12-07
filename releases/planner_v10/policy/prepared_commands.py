"""Reuse target-independent steering; materialize only the selected record.

The frozen geometric controller's steering uses current speed and geometry,
not the requested speed. Each geometry therefore needs one spatial solve;
all speed alternatives retain the same exact longitudinal feedback law.
"""
from .command_conditioning import speed_command
from .numeric_control import prepare as prepare_numeric


def prepare(session,candidate,template):
    if template is None:
        numeric = prepare_numeric(session,candidate)
        numeric['geometry_reused'] = True
        return numeric,numeric
    request = dict(template['request'],target_speed_mps=float(candidate.command_speed))
    channels = speed_command(max(0.,request['ego_speed_mps']),request['target_speed_mps'],
        request['limits'],request['hold_s'])
    result = dict(channels,steer=template['result']['steer'])
    return dict(kind=template['kind'],request=request,result=result,geometry_reused=True),template


def materialize(session,candidate,prepared):
    if prepared.get('kind') == 'direct_optimized_control':
        from .control_coherent import materialize as direct_materialize
        return direct_materialize(session, candidate, prepared)
    if prepared.get('geometry_reused'):
        full = session.prepared_control(candidate)
        if any(full['result'][k] != prepared['result'][k] for k in ('steer','throttle','brake')):
            raise ValueError('Numeric and full selected controller channels differ')
        prepared = full
        if candidate._round_prepared.get('future_target_speeds_mps') is not None:
            prepared['future_target_speeds_mps'] = candidate._round_prepared['future_target_speeds_mps']
        candidate._round_prepared = prepared
    return prepared
