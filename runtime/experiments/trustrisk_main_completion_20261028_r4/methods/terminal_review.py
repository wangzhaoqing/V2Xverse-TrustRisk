"""Recognize evidence-bearing evaluator terminals without assigning safety PASS."""


def blocked_terminal(records):
    if not records:
        return False
    return all(str(r.get('status', '')).strip().lower() == 'failed - agent got blocked'
               and bool(r.get('infractions', {}).get('vehicle_blocked')) for r in records)


def timed_out_terminal(records):
    """Recognize recorded simulation route timeout, never a server/agent exception."""
    import math
    if not records:return False
    for r in records:
        duration=r.get('meta',{}).get('duration_game')
        if str(r.get('status','')).strip().lower()!='failed - agent timed out':return False
        if not r.get('infractions',{}).get('route_timeout'):return False
        if not isinstance(duration,(int,float)) or not math.isfinite(duration) or duration<=0:return False
    return True
