"""Measured body-height occupied columns complement timed object forecasts."""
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


def occupied_rectangles(grid):
    """Lossless run-length rectangles: never fill an unobserved L-shaped gap."""
    active, result = {}, []
    for x in range(len(grid)+1):
        row = grid[x] if x<len(grid) else np.zeros(grid.shape[1],dtype=bool)
        edges = np.flatnonzero(np.diff(np.r_[False,row,False]))
        runs = set(zip(edges[::2].tolist(),edges[1::2].tolist()))
        for run in list(active):
            if run not in runs:
                result.append((active.pop(run),x,run[0],run[1]))
        for run in runs:
            active.setdefault(run,x)
    return result


def clusters(points, extent, body_to_field=None, audit=None,
             height_upper_m=2., represented=None):
    points = points[np.isfinite(points).all(axis=1)]
    x, y, z = points.T
    mask = (x >= -4) & (x < 18) & (abs(y) < 6) & (z > -1) & (z < height_upper_m+.5)
    mask &= (abs(x) > extent[0]) | (abs(y) > extent[1])
    points = points[mask]
    fit = ground_plane(points)
    if audit is not None:
        audit.update(roi_returns=len(points), ground_fit=fit.tolist() if fit is not None else None,
                     status='observed' if fit is not None else 'ground_unresolved',
                     occupancy_contract='measured_body_height_occupied_columns_v2',
                     height_upper_m=float(height_upper_m))
    if fit is None:
        return []
    height = points[:, 2] - np.einsum('ij,j->i', points[:, :2], fit[:2]) - fit[2]
    keep = (height >= .10) & (height <= height_upper_m)
    points, height = points[keep],height[keep]
    if not len(points):return []
    # A fresh represented object's present body is already in the timed field.
    # Do not also freeze those same moving returns as stationary obstacles.
    modeled = np.zeros(len(points),dtype=bool)
    if body_to_field is not None and represented:
        local = transform_cloud(points,body_to_field)[:,[1,0]]
        for track in represented:
            if (track.get('source')=='low_lidar' or track.get('label') not in (0,1)
                    or track.get('age',float('inf'))>.2+1e-6
                    or track.get('occupancy_role')=='unobserved_vehicle_velocity_risk'):
                continue
            delta = local-np.asarray(track['xy'][0])
            sine,cosine = math.sin(track['yaw']),math.cos(track['yaw'])
            length,width = track['extent']
            modeled |= ((np.abs(delta[:,0]*sine+delta[:,1]*cosine)<=length)
                & (np.abs(delta[:,0]*cosine-delta[:,1]*sine)<=width))
    points = points[~modeled]
    if audit is not None:
        audit.update(body_height_returns=int(len(height)),represented_body_returns=int(modeled.sum()),
            unmodeled_body_returns=len(points),tall_component_discarded=False)
    if not len(points):return []
    grid = np.zeros((55,30),dtype=bool)
    cells = np.floor((points[:,:2]+[4,6])/.4).astype(int)
    np.clip(cells,0,np.asarray(grid.shape)-1,out=cells)
    grid[tuple(cells.T)] = True
    components,n = ndimage.label(grid,structure=np.ones((3,3)))
    counts = np.bincount(components[tuple(cells.T)],minlength=n+1)
    grid &= counts[components]>=3
    rectangles = occupied_rectangles(grid)
    boxes = []
    for x0,x1,y0,y1 in rectangles:
        low,high = np.array([x0,y0])*.4-[4,6],np.array([x1,y1])*.4-[4,6]
        corners = np.array([[a,b,0.] for a in (low[0],high[0]) for b in (low[1],high[1])])
        if body_to_field is not None:corners = transform_cloud(corners,body_to_field)
        lo,hi = corners[:,:2].min(0),corners[:,:2].max(0)
        boxes.append((.5*(lo+hi),.5*(hi-lo)+.10,int((x1-x0)*(y1-y0))))
    if audit is not None:
        audit.update(occupied_cells=int(grid.sum()),occupied_rectangles=len(rectangles),
            grid_spacing_m=.4,unobserved_concavity_filled=False,
            represented_body_forecasts_retained=True)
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
    body_top = max(float(v.z) for v in vertices)+.1
    boxes = clusters(np.concatenate(points), exclude, body_to_field, audit,
        height_upper_m=body_top,represented=field.tracks)
    audit['clusters'] = len(boxes)
    knots = int(math.ceil(2./field.dt))+1
    for idx, (center, size, count) in enumerate(boxes):
        # Field XY is [right, forward]; box extents are [half length, half width].
        field.tracks.append(dict(source='low_lidar', id=idx, label=-1,
            geometry='measured_body_height_occupied_columns', xy=[center[::-1].tolist()]*knots,
            yaw=0., extent=size.tolist(), sigma=[.18]*knots, confidence=.8,
            age=0., hits=1, return_count=count, predictor='stationary_occupancy'))
    # Keep a bounded original sensor sample for the next failure diagnosis.
    if int(agent.step)%80==0:
        import os
        trial = os.environ.get('DIVERSITY_TRIAL')
        if trial:
            np.savez(str(Path(trial)/'lidar_occupancy_sample.npz'),
                points_body=np.concatenate(points),body_to_field=body_to_field,
                exclude_extent=exclude,body_height=body_top,step=int(agent.step),
                timestamp=float(agent._l2_field_session.manager._current_timestamp),
                represented_json=__import__('json').dumps([t for t in field.tracks if t['source']!='low_lidar']))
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
