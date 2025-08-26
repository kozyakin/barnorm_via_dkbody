# -*- coding: utf-8 -*-
"""Calculate the polar (dual) polygon for the input polygon by pyhull package

Released on  2025-06-18 13:03:37 +0300
Last updated 2025-07-20 16:32:25 +0300

@author: Victor Kozyakin
"""

import copy
import time

import numpy as np
from matplotlib import pyplot
from matplotlib.ticker import MultipleLocator
from pyhull import qconvex
from pyhull.convex_hull import ConvexHull

# Initial data: specifying the vertices of initial polygon

pts = [[1, -0.5], [-0.8, 1.2], [0.3, 1]]

# Functions


def hull_ordered(_ptls):
    """Reordering verices of the convex hull of initial polygon vertices in
    the order of their facets incidence

    Args:
        _ptls (List): List of points (not necessary closed or somehow organized)

    Returns: _ndarr: dx2 ndarray of coordinates of conveh hull polygon vertices

    """
    _ptls_hull = ConvexHull(_ptls)
    _v = np.array(_ptls_hull.vertices)
    _v_copy = copy.deepcopy(_v)
    _vs = _v[_v[:, 0].argsort()]
    _p = np.array(_ptls_hull.points)
    _ndarr = copy.deepcopy(_p)
    for _i in range(len(_p)):
        if _i > 0:
            _v_copy[_i] = _vs[_v_copy[_i - 1, 1]]
        _ndarr[_i] = _p[_v_copy[_i, 0]]
    _ndarr = np.append(_ndarr, [_ndarr[0]], axis=0)
    return _ndarr


def polar_polygon(_inpol):
    """Calculate the polar (dual) polygon for the input polygon

    Args:
        _inpol: dx2 ndarray or list of of coordinates of input polygon 
        vertices

    Returns:
        dx2 ndarray of corrdinates of polar (dual) polygon vertices
    """
    if type(_inpol).__name__ == 'ndarray':
        _inpol = _inpol.tolist()

    pts_n = qconvex("n", _inpol)
    dim_pts_n = int(pts_n[0])
    num_pts_n = int(pts_n[1])
    pts_n = pts_n[2:]
    pts_n = np.asarray(pts_n)

    # Getting "normalized normal's" coordinates as an ndarray

    normals = np.zeros((num_pts_n, dim_pts_n))
    for _i in range(num_pts_n):
        _ = pts_n[_i].split(" ")
        normals[_i] = np.array(_, dtype=float)
    offset = -normals[:, -1]
    normals = normals[:, [0, 1]] / offset[:, np.newaxis]

    # Reordering the vertices of a normal polygon in the order of order of
    # their facets incidence

    _polr = hull_ordered(normals.tolist())
    return _polr


# Symmetrizing initial polygon: adding symmetrical vertices

pts = np.asarray(pts)
pts = np.concatenate((pts, -pts), axis=0)
pts = pts.tolist()

# Get reorderedf list of verices of the convex hull of initial polygon in
# the order of their facets incidence

ptsn = hull_ordered(pts)

# Computation

t_tick = time.time()

polr = polar_polygon(pts)

comptime = time.time() - t_tick
print("\n", polr)

# Plottng the graphs of the original symmetrized polygon and its polar = the
# polygon of normalized normals

bb = 1.2 * max(np.max(ptsn), -np.min(ptsn), np.max(polr), -np.min(polr))

fig1 = pyplot.figure(num="Polygon and its polar")
ax1 = fig1.add_subplot(111)
ax1.set_xlim(-bb, bb)
ax1.set_ylim(-bb, bb)
ax1.set_aspect(1)
ax1.grid(True, linestyle=":")
ax1.xaxis.set_major_locator(MultipleLocator(1))
ax1.yaxis.set_major_locator(MultipleLocator(1))

ax1.plot(ptsn[:, 0], ptsn[:, 1], "-", color="black")
ax1.plot(polr[:, 0], polr[:, 1], "-", color="red")
pyplot.show()

print("Computation time: ", f"{round(comptime, 6):6.5f} sec.")
