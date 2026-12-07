"""Batch road-grid construction while keeping every original query and order."""
import math
from pathlib import Path
import shutil

import numpy as np


def _ordered_queries(bounds, xs, ys, inside, full_grid):
    # Preserve the exact, first-occurrence order of the boundary points. Only
    # remove an interior lattice point when BOTH original float values match.
    _, first = np.unique(bounds, axis=0, return_index=True)
    boundary = bounds[np.sort(first)]
    keep = inside.copy()
    i = np.searchsorted(xs, boundary[:,0])
    j = np.searchsorted(ys, boundary[:,1])
    valid = (i < len(xs)) & (j < len(ys))
    i, j, points = i[valid], j[valid], boundary[valid]
    exact = (xs[i] == points[:,0]) & (ys[j] == points[:,1])
    keep[i[exact]*len(ys)+j[exact]] = False
    return np.vstack((boundary,full_grid[keep])), len(boundary)


def body_grid(center, heading, extent, spacing):
    length, width = extent
    nx = max(1,int(math.ceil(2.*length/spacing)))+1
    ny = max(1,int(math.ceil(2.*width/spacing)))+1
    right = np.array([-heading[1],heading[0]])
    corners = np.asarray([center+a*length*heading+b*width*right
                          for a,b in ((-1,-1),(-1,1),(1,-1),(1,1))])
    low = np.ceil(corners.min(axis=0)/spacing).astype(np.int64)
    high = np.floor(corners.max(axis=0)/spacing).astype(np.int64)
    xs = np.arange(low[0],high[0]+1,dtype=np.int64)*spacing
    ys = np.arange(low[1],high[1]+1,dtype=np.int64)*spacing
    grid = np.column_stack((np.repeat(xs,len(ys)),np.tile(ys,len(xs))))
    relative = grid-center
    inside = (np.abs(relative.dot(heading))<=length) & (np.abs(relative.dot(right))<=width)
    along = np.linspace(-length,length,nx)[:,None]
    ends = np.array([-width,width])[:,None]
    long_edges = (center+along*heading)[:,None,:]+ends*right
    across = np.linspace(-width,width,ny)[:,None]
    ends = np.array([-length,length])[:,None]
    short_edges = (center+ends*heading)+((across*right)[:,None,:])
    boundary = np.vstack((corners, center,long_edges.reshape(-1,2),short_edges.reshape(-1,2)))
    queries, count = _ordered_queries(boundary,xs,ys,inside,grid)
    return grid[inside],queries,dict(grid_shape=[len(xs),len(ys)],
        world_index_range=[int(low[0]),int(high[0]),int(low[1]),int(high[1])],
        boundary_query_points=count)


def hull_grid(polygon, exact_points, spacing):
    low = np.ceil(polygon.min(axis=0)/spacing).astype(np.int64)
    high = np.floor(polygon.max(axis=0)/spacing).astype(np.int64)
    xs = np.arange(low[0],high[0]+1,dtype=np.int64)*spacing
    ys = np.arange(low[1],high[1]+1,dtype=np.int64)*spacing
    grid = np.column_stack((np.repeat(xs,len(ys)),np.tile(ys,len(xs))))
    inside = np.ones(len(grid),dtype=bool)
    boundary = [exact_points]
    for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
        delta = b-a
        relative = grid-a
        inside &= delta[0]*relative[:,1]-delta[1]*relative[:,0]>=0.
        steps = max(1,int(math.ceil(np.linalg.norm(delta)/spacing)))+1
        boundary.append(np.linspace(a,b,steps))
    queries,count = _ordered_queries(np.vstack(boundary),xs,ys,inside,grid)
    return grid[inside],queries,dict(world_index_range=[int(low[0]),int(high[0]),int(low[1]),int(high[1])],
        exact_corner_center_and_hull_edge_query_points=count)


def stage(folder):
    package = Path(folder)/'l2_field'
    shutil.copyfile(str(Path(__file__)),str(package/'exact_surface_grid.py'))
    for filename, function, arguments, last_line in (
            ('driving_surface.py','_body_grid','center,heading,extent','    return grid,queries,metadata\n'),
            ('execution_prefix.py','hull_grid','polygon,exact_points','        exact_corner_center_and_hull_edge_query_points=exact_count)\n')):
        path = package/filename
        text = path.read_text()
        start = text.index('def '+function+'('+arguments+'):')
        end = text.index(last_line,start)+len(last_line)
        target = function.lstrip('_')
        replacement = ('def '+function+'('+arguments+'):\n    from .exact_surface_grid import '+target+
            ' as build_grid\n    return build_grid('+arguments+',GRID_SPACING_M)\n\n\n')
        path.write_text(text[:start]+replacement+text[end:])
