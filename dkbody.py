# -*- coding: utf-8 -*-
"""Construction of Dranishnikov-Konyagin bodies

Released on  2025-06-18 13:03:37 +0300
Last updated 2025-07-20 10:07:28 +0300

@author: Victor Kozyakin
"""

import math
import platform
import time
from importlib.metadata import version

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


# Computation initialization

t_tick = time.time()

pgn = np.asarray([[1, -1], [1, 1]])
pgn = np.concatenate((pgn, -pgn), axis=0)
scale = 1 / np.max(pgn)
pgn = MultiPoint(pgn)

hull = pgn.convex_hull
hull = shapely.affinity.scale(hull, xfact=scale, yfact=scale)

print("\n  #    rho_min     rho     rho_max  residual  Num_edges\n")

# Iterative computing Dranishnikov-Konyagin body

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

comptime = time.time() - t_tick

# Plotting Dranishnikov-Konyagin body
#
# Calculations of boundary points (p10 and p20) of polygons h10 and h20
# differ in the case if this polygon degenerates into a straight line segment
# (Type = LineString) and in the case if this polygon is non-degenerate -
# has internal points (Type = Polygon)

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

bb = 1.2 * max(np.max(pgn), np.max(
    pgn_A1_scaled), np.max(pgn_A2_scaled)
)

# Plotting Dranishnikov-Konyagin body

fig1 = pyplot.figure(num="Dranishnikov-Konyagin body")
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

pyplot.show()

# Saving plot to pdf-files

# fig1.savefig('dkbody.pdf', bbox_inches='tight')

print(
    "\nModules used:  Python " + platform.python_version(),
    "matplotlib " + version("matplotlib"),
    "numpy " + version("numpy"),
    "shapely " + version("shapely"),
    sep=", ",
)

print("Computation time: ", f"{round(comptime, 6):6.2f} sec.")
