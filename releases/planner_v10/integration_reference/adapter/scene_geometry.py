import math
def transform_dict(t):
    return dict(x=t.location.x, y=t.location.y, z=t.location.z,
                yaw=t.rotation.yaw, pitch=t.rotation.pitch, roll=t.rotation.roll)


def trans(carla, p, dz=0.0):
    return carla.Transform(carla.Location(p['x'], p['y'], p['z'] + dz),
                           carla.Rotation(yaw=p.get('yaw', 0), pitch=p.get('pitch', 0),
                                          roll=p.get('roll', 0)))


def state(actor, snap):
    item = snap.find(actor.id)
    if item is None:
        raise RuntimeError('Actor absent from exact-frame snapshot: %s' % actor.id)
    tf, v, bb = item.get_transform(), item.get_velocity(), actor.bounding_box
    angular = item.get_angular_velocity()
    matrix = tf.get_matrix()
    xyz = [sum(matrix[i][j]*v for j, v in enumerate([bb.location.x, bb.location.y, bb.location.z, 1])) for i in range(3)]
    return dict(id=actor.id, type_id=actor.type_id, x=xyz[0], y=xyz[1], z=xyz[2],
                yaw=tf.rotation.yaw + bb.rotation.yaw, ex=bb.extent.x, ey=bb.extent.y,
                ez=bb.extent.z, pitch=(tf.rotation.pitch+180)%360-180,
                roll=(tf.rotation.roll+180)%360-180,
                speed=math.sqrt(v.x*v.x + v.y*v.y + v.z*v.z), vx=v.x, vy=v.y, vz=v.z,
                velocity_world=dict(x=v.x,y=v.y,z=v.z),
                angular_velocity_degrees_per_s=dict(x=angular.x,y=angular.y,z=angular.z),
                transform=transform_dict(tf))


