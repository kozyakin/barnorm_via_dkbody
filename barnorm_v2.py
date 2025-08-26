# -*- coding: utf-8 -*-
"""Calculation of Barabanov norms through the construction of
Dranishnikov-Konyagin bodies and subsequent calculation of their polars

To calculate the polygonal approximation of the unit sphere in the Barabanov
norm, this program first calculates the polygonal approximation of the
corresponding Dranishnikov-Konyagin body, and then, by taking its polar,
calculates the polygonal approximation of the unit sphere of the Barabanov
norm. This approach, in contrast to the direct implementation of the
max-relaxation algorithm, eliminates the need to calculate inverse matrices
and, thus, expands the capabilities of the max-relaxation algorithm.

Version 2.0
Released on  2025-07-08 10:55:28 +0300
Last updated 2025-08-02 14:42:38 +0300

Version 1.0 was based on direct calculation of the Barabanov norm, without 
intermediate calculation of the Dranishnikov--Konyagin norm (body)
Released on  2019-09-21 12:37:46 +0300

@author: Victor Kozyakin
"""

import math
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import shapely
import shapely.affinity
from matplotlib import pyplot
from matplotlib.ticker import MultipleLocator
from shapely.geometry import LineString, MultiPoint

# Initial data

TOL = 0.0000001
BB_SCALE = 1.4

ALPHA = 0.576
BETA = 0.8
AAA = 0.9
BBB = 1.1
CCC = 1.0
DDD = 0.9

A1 = ALPHA * np.asarray([[AAA, BBB], [0.0, 1.0]])
A2 = BETA * np.asarray([[1.0, 0.0], [CCC, DDD]])

# Functions


def polygonal_norm(_x, _y, _h):
    """Calculate the norm specified by a polygonal unit ball.

    Args:
        _x (real): x-coordinate of vector
        _y (real): y-coordinate of vector
        _h (MultiPoint): polygonal norm unit ball

    Returns:
        real: vector's norm
    """
    _hb = _h.bounds
    _scale = 0.5 * math.sqrt(
        ((_hb[2] - _hb[0]) ** 2 + (_hb[3] - _hb[1]) ** 2) / (_x**2 + _y**2)
    )
    _ll = LineString([(0, 0), (_scale * _x, _scale * _y)])
    _p_int = _ll.intersection(_h).coords
    return math.sqrt((_x**2 + _y**2) / (_p_int[1][0] ** 2 + _p_int[1][1] ** 2))


def min_max_norms_quotent(_g, _h):
    """Calculate the min/max of the quotient g-norm/h-norm.

    Args:
        _g (MultiPoint): polygonal norm unit ball
        _h (MultiPoint): polygonal norm unit ball

    Returns:
        2x0-array: mimimum and maximum of g-norm/h-norm
    """
    _pg = _g.boundary.coords
    _dimg = len(_pg) - 1
    _sg = [1 / polygonal_norm(_pg[i][0], _pg[i][1], _h) for i in range(_dimg)]
    _ph = _h.boundary.coords
    _dimh = len(_ph) - 1
    _sh = [polygonal_norm(_ph[i][0], _ph[i][1], _g) for i in range(_dimh)]
    _sgh = _sg + _sh
    return (min(_sgh), max(_sgh))


def polar_polygon(_inpol):
    """Calculation of polar (dual) polygon for input polygon

    Args:
        _inpol: dx2 ndarray or shapely MultiPoint/Poligon structure
        of coordinates of input polygon vertices

    Returns:
        dx2 ndarray of coordinates of polar (dual) polygon vertices
    """
    _ort_mat = np.asarray([[0, -1], [1, 0]])
    if type(_inpol).__name__ == "MultiPoint":
        _inpol = _inpol.convex_hull
    if type(_inpol).__name__ == "Polygon":
        _inpol = np.asarray(_inpol.boundary.coords)
    _inpol = np.concatenate((_inpol, -_inpol), axis=0)
    _inpol = MultiPoint(_inpol)
    _inpol = _inpol.convex_hull
    _inpol = np.asarray(_inpol.boundary.coords)

    _dual = np.zeros((len(_inpol), 2))

    for _i in range(len(_inpol) - 1):
        _dual[_i] = _ort_mat @ (_inpol[_i + 1] - _inpol[_i])  # see numpy @
        _dual[_i] = _dual[_i] / (_dual[_i] @ _inpol[_i])
    _dual[-1] = _dual[0]
    return _dual


# Computation initialization

t_tick = time.time()

pgn = np.asarray([[1, -1], [1, 1]])
pgn = np.concatenate((pgn, -pgn), axis=0)
scale = 1 / np.max(pgn)
pgn = MultiPoint(pgn)

hull = pgn.convex_hull
hull = shapely.affinity.scale(hull, xfact=scale, yfact=scale)

print("\n  #    rho_min     rho     rho_max  residual  Num_edges\n")

# Iterative computing Dranishnikov-Konyagin + Barabanov bodies

NITER = 0
while True:
    pgn = np.asarray(hull.boundary.coords)

    pgn_A1 = MultiPoint(pgn @ A1)
    hull_A1 = pgn_A1.convex_hull

    pgn_A2 = MultiPoint(pgn @ A2)
    hull_A2 = pgn_A2.convex_hull

    hull_A12 = pgn_A1.union(pgn_A2).convex_hull
    pgn_A12 = MultiPoint(hull_A12.boundary.coords)

    rho_minmax = min_max_norms_quotent(hull, hull_A12)
    rho_max = rho_minmax[1]
    rho_min = rho_minmax[0]
    rho = (rho_max + rho_min) / 2

    residual = rho_max / rho_min - 1.0

    hull = hull.union(shapely.affinity.scale(
        hull_A12, xfact=1 / rho, yfact=1 / rho))
    hull = hull.convex_hull

    NITER += 1
    print(
        f"{NITER:3.0f}.",
        f"{rho_min: .6f}",
        f"{rho: .6f}",
        f"{rho_max: .6f}",
        f"{residual: .6f}",
        "    ",
        len(hull.boundary.coords) - 1,
    )
    scale = 1 / np.max(hull.boundary.coords)
    hull = shapely.affinity.scale(hull, xfact=scale, yfact=scale)

    if (residual) < TOL:
        break

barnorm_sphere = polar_polygon(hull)

comptime = time.time() - t_tick

# Plotting Dranishnikov-Konyagin + Barabanov bodies
#
# Calculations of boundary points (p10 and p20) of polygons h10 and h20
# differ in the case if this polygon degenerates into a straight line segment
# (Type = LineString) and in the case if this polygon is non-degenerate -
# has internal points (Type = Polygon)

scale = max(np.max(barnorm_sphere), -np.min(barnorm_sphere))
barnorm_sphere = barnorm_sphere / scale

hull_A1_scaled = shapely.affinity.scale(hull_A1, xfact=1 / rho, yfact=1 / rho)
if type(hull_A1_scaled).__name__ == "LineString":
    pgn_A1_scaled = np.asarray(hull_A1_scaled.coords)
else:
    pgn_A1_scaled = np.asarray(hull_A1_scaled.boundary.coords)

hull_A2_scaled = shapely.affinity.scale(hull_A2, xfact=1 / rho, yfact=1 / rho)
if type(hull_A2_scaled).__name__ == "LineString":
    pgn_A2_scaled = np.asarray(hull_A2_scaled.coords)
else:
    pgn_A2_scaled = np.asarray(hull_A2_scaled.boundary.coords)

bb = 1.2 * max(
    np.max(barnorm_sphere), np.max(pgn), np.max(
        pgn_A1_scaled), np.max(pgn_A2_scaled)
)

# Plotting Dranishnikov-Konyagin body

fig1 = pyplot.figure(num="Dranishnikov-Konyagin + Barabanov bodies")
ax1 = fig1.add_subplot(111)
ax1.set_xlim(-BB_SCALE * bb, BB_SCALE * bb)
ax1.set_ylim(-BB_SCALE * bb, BB_SCALE * bb)
ax1.set_aspect(1)
ax1.grid(True, linestyle=":")
ax1.xaxis.set_major_locator(MultipleLocator(1))
ax1.yaxis.set_major_locator(MultipleLocator(1))

ax1.plot(pgn_A1_scaled[:, 0], pgn_A1_scaled[:, 1],
         ":", color="red", linewidth=1.25)
ax1.plot(pgn_A2_scaled[:, 0], pgn_A2_scaled[:, 1],
         "--", color="blue", linewidth=1)
ax1.plot(pgn[:, 0], pgn[:, 1], "-", color="black")
ax1.plot(barnorm_sphere[:, 0], barnorm_sphere[:, 1], "-", color="green")

pyplot.show()

# Saving plot to pdf-files

current_filename = os.path.basename(__file__)
filename_without_extension = Path(current_filename).stem
# fig1.savefig(filename_without_extension + '.pdf', bbox_inches='tight')

print(
    "\nModules used:  Python " + platform.python_version(),
    "matplotlib " + version("matplotlib"),
    "numpy " + version("numpy"),
    "shapely " + version("shapely"),
    sep=", ",
)

print("Computation time: ", f"{round(comptime, 6):6.2f} sec.")
