"""Diagnostic reconstruction of the native L3 braking action.

This deliberately does not brake along the newly proposed lateral path.
Native L3 constructs its own constant-nominal-curvature rollout and applies
``manager._nominal_steer`` while braking. A failed verification remains an
explicit failed diagnostic, rather than a veto on a separately safe moving
candidate or an invented certificate for a different steering action.
"""
import math

import numpy as np

from .lattice import make_candidate


CONTRACT = 'native_braking_rollout_v1'
MATCH_TOLERANCE = 1e-5


def _error(first, second):
    left, right = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if left.shape != right.shape or not left.size or not np.isfinite(left).all() or not np.isfinite(right).all():
        return None
    return float(np.max(np.abs(left-right)))


def native_braking_rollout(manager, module, actor):
    """Return the actual ten-knot native emergency candidate, with diagnostics.

    The native method currently uses the input array's length, not its points,
    and generates its own curvature geometry. The returned candidate and its
    native metrics, path, waypoints and execution bounds are never replaced.
    ``kinematic_proof.ok`` requires a feasible independently reconstructed
    lattice stop on that same geometry, matching all three trajectories.

    This verifies equivalence within the existing native braking model. It is
    not an additional identification or guarantee of unmodelled actuators.
    """
    candidate = manager._emergency_stop_candidate(
        np.zeros((10, 2), dtype=float), manager._physical_predictions, actor)
    try:
        steer = float(getattr(manager, '_nominal_steer', float('nan')))
    except (TypeError,ValueError):
        steer = float('nan')
    valid_steer = math.isfinite(steer) and -1. <= steer <= 1.
    candidate.backup_control = dict(steer=steer if math.isfinite(steer) else None,
                                    brake=1., throttle=0.)
    proof = dict(ok=False, contract=CONTRACT, diagnostic_only=True,
                 source='manager._emergency_stop_candidate',
                 steering_source='manager._nominal_steer',
                 native_steer_valid=valid_steer,
                 horizon_steps=10, horizon_s=float(manager.planner_dt)*10.,
                 match_tolerance_m=MATCH_TOLERANCE,
                 reason='native_braking_unvalidated')
    candidate.kinematic_proof = proof
    candidate.backup_advisory = True
    try:
        native_geometry = np.asarray(candidate.path.points, dtype=float)
        native_xy = np.asarray(candidate.waypoints, dtype=float)
        native_bounds = candidate.execution_bounds
        if (native_geometry.ndim != 2 or native_geometry.shape != (10,2)
                or native_xy.shape != (10,2) or len(native_bounds) != 2
                or not np.isfinite(native_geometry).all()
                or not np.isfinite(native_xy).all()
                or candidate.profile.kind != 'stop'
                or candidate.profile.name != 'emergency_stop'
                or not np.isfinite(candidate.command_speed)
                or abs(candidate.command_speed) > 1e-8):
            proof['reason']='invalid_native_braking_contract'
            return candidate
        reference = make_candidate(manager,module,native_geometry,0.,stop=True)
        if reference is None:
            proof['reason']='native_braking_dynamics_unproven'
            return candidate
        reference_proof = dict(reference.kinematic_proof)
        geometry_error = _error(native_geometry,reference.path.points)
        nominal_error = _error(native_xy,reference.waypoints)
        bounds_errors = [_error(a,b) for a,b in zip(native_bounds,reference.execution_bounds)]
        if len(bounds_errors) != 2:
            bounds_errors = [None,None]
        matches = all(error is not None and error<=MATCH_TOLERANCE
                      for error in [geometry_error,nominal_error]+bounds_errors)
        source_ok = reference_proof.get('ok') is True
        # Carry the independently computed physical limits, but never copy its
        # success bit before checking the actual native trajectories and steer.
        proof.update({key:value for key,value in reference_proof.items() if key!='ok'})
        proof.update(geometry_match_error_m=geometry_error,
                     nominal_match_error_m=nominal_error,
                     execution_bounds_match_error_m=bounds_errors,
                     source_geometry_unchanged=True,
                     ok=bool(valid_steer and source_ok and matches))
        proof['reason']=('native_braking_model_and_control_bound' if proof['ok'] else
                         'invalid_native_braking_steer' if not valid_steer else
                         'native_braking_rollout_mismatch' if not matches else
                         'native_braking_dynamics_unproven')
    except (AttributeError,TypeError,ValueError,RuntimeError,IndexError) as error:
        proof.update(ok=False,reason='native_braking_diagnostics_unavailable',
                     detail=type(error).__name__+': '+str(error))
    return candidate
