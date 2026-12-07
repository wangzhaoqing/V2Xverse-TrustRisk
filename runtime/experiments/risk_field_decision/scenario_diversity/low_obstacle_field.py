"""Near-road lidar returns supplement object forecasts with occupied footprints."""
import math
from pathlib import Path
import shutil

import numpy as np
from scipy import ndimage


def ground_plane(points):
    # Fit the lower envelope of 1 m tiles rather than weighting by ring density.
    near = points[(points[:, 2] > -.7) & (points[:, 2] < .45)]
    if len(near) < 12:
        return None
    _, inverse = np.unique(np.floor(near[:, :2]), axis=0, return_inverse=True)
    order = np.argsort(near[:, 2], kind='stable')
    _, first = np.unique(inverse[order], return_index=True)
    feet = near[order[first]]
    if len(feet) < 12:
        return None
    design = np.column_stack((feet[:, :2], np.ones(len(feet))))
    used = np.ones(len(feet), dtype=bool)
    for _ in range(3):
        fit, _, rank, _ = np.linalg.lstsq(design[used], feet[used, 2], rcond=None)
        if rank != 3 or np.linalg.norm(fit[:2]) > .16 or abs(fit[2]) > .48:
            return None
        used = np.abs(feet[:, 2] - np.einsum('ij,j->i', design, fit)) < .09
        if used.sum() < 12:
            return None
    return fit


def transform_cloud(xyz, matrix):
    return np.einsum('ij,kj->ki', matrix[:3, :3], xyz) + matrix[:3, 3]


def clusters(points, extent, body_to_field=None, audit=None):
    # Fit heights in ego body coordinates so a road-aligned pitched sensor
    # observes a horizontal ground. Bounds go to the planner's gravity-level frame.
    points = points[np.isfinite(points).all(axis=1)]
    x, y, z = points.T
    mask = (x >= -4) & (x < 18) & (abs(y) < 6) & (z > -1) & (z < 3)
    mask &= (abs(x) > extent[0]) | (abs(y) > extent[1])
    points = points[mask]
    fit = ground_plane(points)
    if audit is not None:
        audit.update(roi_returns=len(points), ground_fit=fit.tolist() if fit is not None else None,
                     status='observed' if fit is not None else 'ground_unresolved')
    if fit is None:
        return []
    height = points[:, 2] - np.einsum('ij,j->i', points[:, :2], fit[:2]) - fit[2]
    above = height >= .10
    points, height = points[above], height[above]
    grid = np.zeros((55, 30), dtype=bool)
    cells = np.floor((points[:, :2] + [4, 6]) / .4).astype(int)
    np.clip(cells, 0, np.asarray(grid.shape)-1, out=cells)
    grid[tuple(cells.T)] = True
    components, n = ndimage.label(grid, structure=np.ones((3, 3)))
    groups = components[tuple(cells.T)]
    boxes = []
    for index in range(1, n+1):
        subset = groups == index
        count = int(subset.sum())
        if count < 3 or not .14 <= height[subset].max() <= .90:
            continue
        cloud = points[subset]
        if body_to_field is not None:
            cloud = transform_cloud(cloud, body_to_field)
        low, high = cloud[:, :2].min(0), cloud[:, :2].max(0)
        boxes.append((.5*(low+high), .5*(high-low)+.18, count))
    return boxes


def snapshot(ego, roadside, ages):
    # The ordinary PnP preprocessing mutates views into the lidar packets.
    # Retain only raw sensor XYZ and the delivered RSU's calibrated translation.
    def xyz(packet):
        points = np.asarray(packet['lidar'])
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError('Invalid raw XYZ lidar buffer')
        return points[:, :3].copy()
    ego_xyz = xyz(ego)
    if roadside is None or not ages or ages[0] is None or not abs(ages[0]) < 1e-5:
        return ego_xyz, None, None
    location = [roadside['measurements']['lidar_pose_'+axis] for axis in 'xyz']
    return ego_xyz, xyz(roadside), np.asarray(location, dtype=float)


def add_observations(field, agent, packets, actor, streams):
    ego_xyz, rsu_xyz, rsu_mount_xyz = packets
    pose = actor.get_transform()
    body_to_world = np.asarray(pose.get_matrix(), dtype=float)
    points = [transform_cloud(ego_xyz, np.asarray(agent.lidar_pose.get_matrix()))]
    if rsu_xyz is not None:
        rsu_to_world = np.asarray(agent.rsu[0].lidar_pose.get_matrix())
        rsu_to_world[:3, 3] = rsu_mount_xyz
        rsu_to_body = np.asarray(pose.get_inverse_matrix()) @ rsu_to_world
        points.append(transform_cloud(rsu_xyz, rsu_to_body))

    # Match the exact measured origin/yaw used by SourceStreams for its forecasts.
    c, s = math.cos(streams.yaw), math.sin(streams.yaw)
    world_to_field = np.eye(4)
    world_to_field[:2, :2] = [[c, s], [-s, c]]
    world_to_field[:2, 3] = -world_to_field[:2, :2] @ streams.origin
    body_to_field = world_to_field @ body_to_world
    vertices = actor.bounding_box.get_local_vertices()
    exclude = np.max([[abs(v.x), abs(v.y)] for v in vertices], axis=0) + .12
    audit = dict(ego_returns=len(ego_xyz), rsu_returns=len(rsu_xyz) if rsu_xyz is not None else 0,
                 field_origin=np.asarray(streams.origin).tolist(), field_basis=[[-s,c],[c,s]])
    boxes = clusters(np.concatenate(points), exclude, body_to_field, audit)
    audit['clusters'] = len(boxes)
    knots = int(math.ceil(2./field.dt))+1
    for idx, (center, size, count) in enumerate(boxes):
        # Field XY is [right, forward]; box extents are [half length, half width].
        field.tracks.append(dict(source='low_lidar', id=idx, label=-1,
            geometry='low_return_cluster', xy=[center[::-1].tolist()]*knots,
            yaw=0., extent=size.tolist(), sigma=[.18]*knots, confidence=.8,
            age=0., hits=1, return_count=count, predictor='stationary_occupancy'))
    return audit


def stage(folder):
    package = Path(folder)/'l2_field'
    shutil.copyfile(str(Path(__file__)), str(package/'low_obstacle_field.py'))

    def insert(name, old, new):
        path = package/name
        source = path.read_text()
        if source.count(old) != 1:
            raise ValueError('Low obstacle adapter mismatch: '+name)
        path.write_text(source.replace(old, new))

    anchor = '    agent._l2_field_session.streams.update(agent.infer, ego_data[0],'
    insert('online.py', anchor, '''    if os.environ.get('TRUSTRISK_FIELD_PLANNER') == '1':
        from .low_obstacle_field import snapshot
        agent._l2_field_session.lidar_packets = snapshot(
            ego_data[0], rsu_data[0] if rsu_data else None, quality.get('aoi_s', []))
''' + anchor)
    anchor = '            data.update(field_built=True,tracks=field.tracks,'
    insert('risk_planner.py', anchor, '''            from .low_obstacle_field import add_observations
            data['low_lidar'] = add_observations(field, self.agent, self.lidar_packets, actor, self.streams)
''' + anchor)
    for name in ('contact.py', 'corridor.py'):
        insert(name, "not in ('fused','ego','rsu')", "not in ('fused','ego','rsu','low_lidar')")
    # The HUD's legacy fallback uses the actor's tilted axes. Publish the actual
    # horizontal field frame with the synchronized track packet in candidate runs.
    insert('../hud_output.py', "    plan = getattr(agent,'_hud_world_plan',[])",
           """    if field is not None:
        anchor = agent._l2_field_session.pending.get('low_lidar')
        if anchor and field['step'] == agent._l2_field_session.pending['step']:
            field.update(origin=anchor['field_origin'], basis=anchor['field_basis'])
    plan = getattr(agent,'_hud_world_plan',[])""")
