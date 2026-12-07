"""Distinguish fully certified standstill waiting from urgent emergency."""
import math


def urgent(manager,baseline,selected,speed):
    try:
        if not math.isfinite(speed) or not math.isfinite(manager.general_immediate_ttc):return True
        if manager._immediate_takeover_actor(baseline,speed) is not None:return True
        # Preserve rear threats as well as the existing front/VRU emergency rule.
        for candidate in (baseline,selected):
            for actor in candidate.metrics.actor_risks:
                ttc=float(actor.collision_ttc)
                if actor.hard_relevant and math.isnan(ttc):return True
                if actor.hard_relevant and math.isfinite(ttc) and ttc<=manager.general_immediate_ttc:return True
        return False
    except (AttributeError,ValueError,TypeError):return True


def certified_wait(manager,baseline,selected,frame,speed,step,fresh):
    if not math.isfinite(speed) or not fresh or abs(speed)>.1 or selected.command_speed!=0. or urgent(manager,baseline,selected,speed):return False
    if frame.get('error') or frame.get('native_emergency_veto') or not frame.get('field_built'):return False
    certificate=frame.get('emergency_candidate') or {}
    prefix=certificate.get('execution_prefix') or {}
    control=certificate.get('backup_control')
    if control is None or control!=getattr(selected,'backup_control',None):return False
    if control.get('throttle')!=0. or control.get('brake')!=1.:return False
    steer=control.get('steer',float('nan'))
    if not math.isfinite(steer) or not -1.<=steer<=1.:return False
    if prefix.get('own_state',{}).get('step')!=step:return False
    return bool(all(certificate.get(k,{}).get('ok') is True for k in
        ('contact','road','nominal_road','driving_surface','execution_prefix','route_corridor'))
        and len(certificate.get('execution_bounds_road',[]))==2
        and all(c.get('ok') is True for c in certificate['execution_bounds_road'])
        and selected.metrics.collision_free and selected.metrics.hard_safe)


class WaitConfirmation:
    def __init__(self):self.since=None;self.last=None
    def update(self,now,eligible):
        if not math.isfinite(now):raise ValueError('Invalid observation clock')
        if not eligible or (self.last is not None and (now<self.last or now-self.last>.250001)):
            self.since=None
        self.last=now
        if eligible and self.since is None:self.since=now
        return bool(eligible and now-self.since>=.6-1e-7)
