from __future__ import print_function

import os


def env_flag(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().lower() in ("1", "true", "yes", "on")


FAST_EVAL = env_flag("FAST_EVAL", False)


def compact_decision_signature(decision):
    """Event-oriented signature used only in FAST_EVAL mode.

    Actor position buckets and per-frame release counters are deliberately
    omitted so unchanged states do not flood stdout. Actor identity, reason,
    selected action, and safety level remain visible.
    """
    metrics = getattr(decision, "selected_metrics", None)
    actor = getattr(metrics, "critical_actor", None)
    actor_id = getattr(actor, "actor_id", None)
    actor_reason = getattr(actor, "reason", None)
    reason = str(getattr(decision, "reason", "unknown")).split(":", 1)[0]
    selected = getattr(decision, "selected", None)
    selected_name = getattr(selected, "name", "unknown")
    return (
        int(getattr(decision, "level", -1)),
        str(getattr(decision, "state", "unknown")),
        str(getattr(decision, "execution_mode", "unknown")),
        str(selected_name),
        actor_id,
        actor_reason,
        reason,
    )

