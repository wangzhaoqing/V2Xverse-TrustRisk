"""Shared evaluation correction: legal red waiting is not unexplained blockage.

The existing 30 s blockage limit, route completion and collision/traffic-rule
criteria are unchanged. Only time continuously verified inside the actual
red/yellow signal trigger is excluded from that one immobility timer.
"""
import json
import os
from pathlib import Path

from signal_geometry import observe


def pause_interval(criterion, now, eligible):
    previous = getattr(criterion, '_legal_wait_previous_now', None)
    delta = 0. if previous is None else now-previous
    paused = 0.
    if (eligible and getattr(criterion, '_legal_wait_previous_eligible', False)
            and 0. <= delta <= .3 and criterion._time_last_valid_state is not None):
        criterion._time_last_valid_state += delta
        paused = delta
    criterion._legal_wait_previous_now = now
    criterion._legal_wait_previous_eligible = eligible
    criterion._legal_wait_paused_s = getattr(criterion, '_legal_wait_paused_s', 0.)+paused
    return paused


def install():
    from srunner.scenariomanager.scenarioatomics.atomic_criteria import ActorSpeedAboveThresholdTest
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    cls = ActorSpeedAboveThresholdTest
    if getattr(cls, '_legal_signal_wait_installed', False):
        return
    original = cls.update

    def update(criterion):
        now = float(GameTime.get_time())
        speed = CarlaDataProvider.get_velocity(criterion._actor)
        signal = {}
        if speed is not None and speed < criterion._speed_threshold:
            try:
                signal = observe(criterion._actor)
            except (AttributeError, RuntimeError, ValueError):
                pass
        eligible = bool(signal.get('source') == 'current_public_light_and_own_body_trigger_geometry'
            and signal.get('affected') and signal.get('state') in ('red','yellow'))
        paused = pause_interval(criterion,now,eligible)
        result = original(criterion)
        folder = os.environ.get('DIVERSITY_TRIAL')
        last = getattr(criterion, '_legal_wait_last_written', float('-inf'))
        if folder and (now-last>=1. or eligible!=getattr(criterion,'_legal_wait_last_logged',False)):
            record = dict(time=now,eligible=eligible,signal=signal,
                excluded_signal_wait_seconds=criterion._legal_wait_paused_s,
                unexplained_low_speed_seconds=0. if criterion._time_last_valid_state is None
                    else max(0.,now-criterion._time_last_valid_state),
                original_blockage_limit_seconds=criterion._below_threshold_max_time,
                scope='shared evaluation only; no driving decision or route/collision criterion changed')
            with (Path(folder)/'legal_signal_wait.jsonl').open('a') as stream:
                stream.write(json.dumps(record)+'\n')
            criterion._legal_wait_last_written = now
            criterion._legal_wait_last_logged = eligible
        return result

    cls.update = update
    cls._legal_signal_wait_installed = True
