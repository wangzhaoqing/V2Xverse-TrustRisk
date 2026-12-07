"""Keep delivered measurements/predictions, remove extra invented envelopes."""
import copy
from collections import Counter


def simplify(tracks):
    result=[]
    removed=Counter()
    for original in tracks:
        state=original.get('motion_support',{}).get('state')
        if original.get('occupancy_role')=='unobserved_vehicle_velocity_risk':
            removed['unobserved_extreme_vehicle_motion']+=1
            continue
        if state=='possible_pedestrian_start_crossing':
            removed['hypothetical_pedestrian_start']+=1
            continue
        track=copy.deepcopy(original)
        if (float(track.get('age',0.)) > .6 and float(track.get('confidence',1.)) < .5
                and track.get('source') != 'low_lidar'):
            track['occupancy_role']='coasted_low_confidence_risk'
            removed['stale_low_confidence_hard_occupancy_reclassified_as_risk']+=1
        acceleration=track.pop('acceleration_support',None)
        if acceleration:
            track['xy']=acceleration['base_xy']
            if acceleration['base_extent_knots'] is None:track.pop('extent_knots',None)
            else:track['extent_knots']=acceleration['base_extent_knots']
            removed['extra_acceleration_range']+=1
        if state=='observed_cv_initialization_range':
            track.pop('extent_knots',None)
            removed['extra_velocity_range_inflation']+=1
        result.append(track)
    return result,dict(input_tracks=len(tracks),retained_tracks=len(result),removed=dict(removed),
        policy='measured full bodies and nominal delivered/observed forecasts only; original observations and LiDAR obstacles retained')
