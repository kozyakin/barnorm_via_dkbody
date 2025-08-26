# -*- coding: utf-8 -*-
"""Dranishnikov-Konyagin bodies for symmetric matrix sets (minimizing algorithm).

Released on  2025-06-03 12:07:30 +0300
Last updated 2025-06-26 13:19:32 +0300

@author: Victor Kozyakin
"""

import math
import platform
import time
from datetime import datetime
from importlib.metadata import version

import numpy as np
import scipy
import shapely
import shapely.affinity
from matplotlib import pyplot
from matplotlib.ticker import MultipleLocator
from pytz import timezone
from shapely.geometry import LineString, MultiPoint
from tzlocal import get_localzone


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
    _scale = 0.5 * math.sqrt(((_hb[2] - _hb[0])**2 + (_hb[3] - _hb[1])**2) /
                             (_x**2 + _y**2))
    _ll = LineString([(0, 0), (_scale * _x, _scale * _y)])
    _p_int = _ll.intersection(_h).coords
    return math.sqrt((_x**2 + _y**2) / (_p_int[1][0]**2 + _p_int[1][1]**2))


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


def matrix_angular_coord(_a, _t):
    """Calculate the angular coordinate of vector Ax given vector x.

    Args:
        _a (2x2 np.array): input matrix A
        _t (nx1 np.array): array of input angles of x's

    Returns:
        [nx1 np.array]: array of output angles of Ax's
    """
    _cos_t = math.cos(_t)
    _sin_t = math.sin(_t)
    _vec_t = np.asarray([_cos_t, _sin_t])
    _rot_back = np.asarray([[_cos_t, _sin_t], [-_sin_t, _cos_t]])
    _vec_a = _rot_back @ _a @ _vec_t
    return _t + math.atan2(_vec_a[1], _vec_a[0])


# Initialization

t_tick = time.time()
t_barnorm_comp = float(0)

TOL = 0.0000001
NUM_CIRC = 50
BB_SCALE = 1.4

LA0 = 1.1
MU0 = 0.7
A0A = LA0
A0B = 0.0
A0D = MU0

LA1 = 1.2
MU1 = 0.8
A1A = (LA1 + MU1) / 2.
A1B = (LA1 - MU1) / 2.
A1D = A1A

A0 = np.asarray([[A0A, A0B], [A0B, A0D]])
A1 = np.asarray([[A1A, A1B], [A1B, A1D]])

# Singular values of matrices

svv0 = scipy.linalg.svdvals(A0)
svv1 = scipy.linalg.svdvals(A1)
rho = max(svv0[0], svv1[0])

# Computation initialization

INV_A0 = np.linalg.inv(A0)
INV_A1 = np.linalg.inv(A1)

# Initial Euclidean unit ball

p0 = np.asarray([[1, 0]])
for i in range(1, NUM_CIRC - 1):
    p0 = np.concatenate(
        (p0, [[math.cos((i * math.pi) / NUM_CIRC),
               math.sin((i * math.pi) / NUM_CIRC)]]), axis=0)
p0 = np.concatenate((p0, -p0), axis=0)
p0 = MultiPoint(p0)
h0 = p0.convex_hull

scale0 = 1 / max(h0.bounds[2], h0.bounds[3])
h0 = shapely.affinity.scale(h0, xfact=scale0, yfact=scale0)

t_ini = time.time() - t_tick

print("\n  #    rho_min     rho     rho_max  residual  Num_edges\n")

# Computation iterations

NITER = 0.0
while True:
    t_tick = time.time()

    p0 = np.array(h0.boundary.coords)

    p1 = MultiPoint(p0 @ A0)
    h1 = p1.convex_hull

    p2 = MultiPoint(p0 @ A1)
    h2 = p2.convex_hull

    h12 = h1.union(h2)
    h12 = h12.convex_hull
    p12 = MultiPoint(h12.boundary.coords)

    rho_minmax = min_max_norms_quotent(h0, h12)
    rho_max = rho_minmax[1]
    rho_min = rho_minmax[0]
    residual = rho_max / rho_min - 1.0

    h0 = shapely.affinity.scale(h12, xfact=1.0 / rho, yfact=1.0 / rho)
    h0 = h0.convex_hull

    t_barnorm_comp += time.time() - t_tick

    NITER += 1
    print(
        f"{NITER:3.0f}.",
        f"{rho_min: .6f}",
        f"{rho: .6f}",
        f"{rho_max: .6f}",
        f"{residual: .6f}",
        "    ",
        len(h0.boundary.coords) - 1,
    )
    scale0 = 1.0 / max(h0.bounds[2], h0.bounds[3])
    h0 = shapely.affinity.scale(h0, xfact=scale0, yfact=scale0)

    if (residual) < TOL:
        break

# Plotting Dranishnikov-Konyagin body

t_tick = time.time()

h10 = shapely.affinity.scale(h1, xfact=1.0 / rho, yfact=1.0 / rho)
p10 = np.array(h10.boundary.coords)

h20 = shapely.affinity.scale(h2, xfact=1.0 / rho, yfact=1.0 / rho)
p20 = np.array(h20.boundary.coords)

bb = 1.0 * max(
    h0.bounds[2],
    h10.bounds[2],
    h20.bounds[2],
    h0.bounds[3],
    h10.bounds[3],
    h20.bounds[3],
)

pyplot.rc("text", usetex=True)
pyplot.rc("font", family="serif")

# =================================================================
# Tuning the LaTex preamble (e.g. for international support)
#
# pyplot.rcParams['text.latex.preamble'] = \
#     r'\usepackage[utf8]{inputenc}' + '\n' + \
#     r'\usepackage[russian]{babel}' + '\n' + \
#     r'\usepackage{amsmath}'
# =================================================================

# Plotting Dranishnikov-Konyagin body

fig1 = pyplot.figure(num="Dranishnikov-Konyagin body", dpi=108)
ax1 = fig1.add_subplot(111)
ax1.set_xlim(-BB_SCALE * bb, BB_SCALE * bb)
ax1.set_ylim(-BB_SCALE * bb, BB_SCALE * bb)
ax1.set_aspect(1)
ax1.tick_params(labelsize=16)
ax1.grid(True, linestyle=":")
ax1.xaxis.set_major_locator(MultipleLocator(1))
ax1.yaxis.set_major_locator(MultipleLocator(1))

ax1.plot(p10[:, 0], p10[:, 1], ":", color="red", linewidth=1.25)
ax1.plot(p20[:, 0], p20[:, 1], "--", color="blue", linewidth=1)
ax1.plot(p0[:, 0], p0[:, 1], "-", color="black")

t_plot = time.time() - t_tick
pyplot.show()

# Saving plots to pdf-files

#fig1.savefig('dkbody-symset.pdf', bbox_inches='tight')

# Computation timing

t_compute = t_barnorm_comp
t_total = t_ini + t_plot + t_compute


print("\nInitialization: ", f"{round(t_ini, 6):6.2f} sec.")
print("Computations:   ", f"{round(t_compute, 6):6.2f} sec.")
print("Plotting:       ", f"{round(t_plot, 6):6.2f} sec.")
print("Total:          ", f"{round(t_total, 6):6.2f} sec.")

print(
    "\nModules used:  Python " + platform.python_version(),
    "matplotlib " + version("matplotlib"),
    "numpy " + version("numpy"),
    "scipy " + version("scipy"),
    "shapely " + version("shapely"),
    sep=", ",
)

# Get datetime.now in UTC and then convert to local time zone
now_local = datetime.now(timezone("UTC")).astimezone(get_localzone())
print("Compiled on " + now_local.strftime("%Y-%m-%d %H:%M:%S %z") + "\n")
