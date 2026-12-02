"""Read-only rotated body and surface evidence; no automatic priority approval."""
import json


def body(actor, carla):
    box=actor.bounding_box;a=actor.get_transform().get_matrix()
    b=carla.Transform(box.location,box.rotation).get_matrix()
    matrix=[[sum(a[i][k]*b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
    def transform(x,y,z):
        v=[x,y,z,1.]
        return dict(zip(['x','y','z'],[sum(matrix[i][j]*v[j] for j in range(4)) for i in range(3)]))
    vertices=[transform(x,y,z) for x in [-box.extent.x,box.extent.x]
              for y in [-box.extent.y,box.extent.y] for z in [-box.extent.z,box.extent.z]]
    samples=[transform(x,y,-box.extent.z) for x in [-box.extent.x,0.,box.extent.x]
             for y in [-box.extent.y,0.,box.extent.y]]
    return vertices,samples


def capture(scene,row):
    import carla
    if not hasattr(scene,'_reference_map'):scene._reference_map=scene.world.get_map()
    result=dict(frame=row['frame'],elapsed=row['elapsed'],staging=row['staging'],roles={})
    for role,actor in [('ego',scene.ego),('target',scene.target)]:
        vertices,samples=body(actor,carla)
        for q in samples:
            location=carla.Location(x=q['x'],y=q['y'],z=actor.get_location().z)
            wp=scene._reference_map.get_waypoint(location,project_to_road=False,lane_type=carla.LaneType.Any)
            driving=scene._reference_map.get_waypoint(location,project_to_road=False,lane_type=carla.LaneType.Driving)
            q['driving_union']=bool(driving is not None and abs(driving.transform.location.z-location.z)<.5)
            q['lane']=None if wp is None else dict(type=str(wp.lane_type),road=wp.road_id,lane=wp.lane_id,
                width=wp.lane_width,junction=wp.is_junction,road_z=wp.transform.location.z)
        result['roles'][role]=dict(type_id=actor.type_id,vertices=vertices,ground_samples=samples,
            all_samples_driving=all(q['driving_union'] for q in samples))
    result['scope']='5Hz plus release-frame rotated bounding box/9 footprint samples; not mesh, continuous containment or priority proof'
    with (scene.folder/(scene.prefix+'_reference_surface.jsonl')).open('a') as stream:
        stream.write(json.dumps(result,allow_nan=False)+'\n')
