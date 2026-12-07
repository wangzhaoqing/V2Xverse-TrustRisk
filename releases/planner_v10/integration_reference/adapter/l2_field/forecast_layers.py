"""Separate measured-motion occupancy from an unobserved velocity prior.

A one-observation 35 m/s possibility is a ranking risk, not a measured
vehicle sweeping 70 metres. Its complete current body and nominal forecast
remain a separate hard-contact hypothesis. Occluded pedestrian motion and
observed vehicle motion/acceleration keep their existing hard-contact role.
"""
PRIOR_ROLE = 'unobserved_vehicle_velocity_risk'
PRIOR_MAXIMUM = .95


def maximum(track):
    return PRIOR_MAXIMUM if track.get('occupancy_role') in (PRIOR_ROLE,'coasted_low_confidence_risk') else 1.


def hard_tracks(field):
    return [t for t in field.tracks if t.get('occupancy_role') != PRIOR_ROLE]
