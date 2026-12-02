"""Check the intended lane corridor independently of nearest-lane identity."""
import math

def check_point(p,expected,projected,required_margin=.35):
    if expected is None:return {'accepted':False,'reason':'EXPECTED_XODR_WAYPOINT_MISSING'}
    tf=expected.transform;yaw=math.radians(tf.rotation.yaw)
    dx=p['x']-tf.location.x;dy=p['y']-tf.location.y
    longitudinal=math.cos(yaw)*dx+math.sin(yaw)*dy
    lateral=-math.sin(yaw)*dx+math.cos(yaw)*dy
    margin=expected.lane_width/2.-abs(lateral);height=abs(tf.location.z-p['z'])
    item=dict(expected_road=expected.road_id,expected_lane=expected.lane_id,
              expected_section=expected.section_id,longitudinal_error_m=longitudinal,
              lateral_m=lateral,center_to_edge_m=margin,height_difference_m=height,
              accepted=False)
    if (expected.road_id,expected.lane_id,expected.section_id)!=(p['road_id'],p['lane_id'],p['section_id']):
        item['reason']='EXPECTED_WAYPOINT_ID_MISMATCH';return item
    if abs(longitudinal)>.15 or margin<required_margin or height>.5:
        item['reason']='OUTSIDE_EXPECTED_CORRIDOR';return item
    if projected is None:item['reason']='NO_DRIVING_OR_BIKING_SURFACE';return item
    item.update(projected_road=projected.road_id,projected_lane=projected.lane_id)
    if abs(projected.transform.location.z-p['z'])>.5:
        item['reason']='PROJECTED_HEIGHT_MISMATCH';return item
    if (projected.road_id,projected.lane_id,projected.section_id)==(expected.road_id,expected.lane_id,expected.section_id):
        item.update(accepted=True,reason='EXACT_LANE_AND_CORRIDOR');return item
    if expected.is_junction and projected.is_junction:
        ej,pj=expected.get_junction(),projected.get_junction()
        if ej is not None and pj is not None and ej.id==pj.id:
            item.update(accepted=True,reason='SAME_JUNCTION_OVERLAP_WITH_EXPECTED_CORRIDOR',junction_id=ej.id);return item
    item['reason']='OTHER_LANE_OUTSIDE_SAME_JUNCTION';return item


def surface_check(m,carla,path):
    audit=[]
    for i,p in enumerate(path):
        expected=m.get_waypoint_xodr(p['road_id'],p['lane_id'],p['s'])
        projected=m.get_waypoint(carla.Location(p['x'],p['y'],p['z']),project_to_road=False,
                                lane_type=carla.LaneType.Driving|carla.LaneType.Biking)
        item=check_point(p,expected,projected);item['index']=i;audit.append(item)
    return [x for x in audit if not x['accepted']],audit
