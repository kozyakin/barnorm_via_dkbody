# -*- coding: utf-8 -*-
"""Calculate the polar (dual) polygon for the input polygon by shapely package

Released on  2025-06-18 13:03:37 +0300
Last updated 2025-07-20 16:28:27 +0300

@author: Victor Kozyakin
"""

import time

import numpy as np
from matplotlib import pyplot
from matplotlib.ticker import MultipleLocator
from shapely.geometry import MultiPoint

# Initial data: specifying the vertices of initial polygon

pts = [[1, -0.5], [-0.8, 1.2], [0.3, 1]]

# Function


def polar_polygon(_inpol):
    """Calculate the polar (dual) polygon for the input polygon

    Args:
        _inpol: dx2 ndarray or shapely MultiPoint/Poligon structure
        of coordinates of input polygon vertices

    Returns:
        dx2 ndarray of corrdinates of polar (dual) polygon vertices
    """
    _ort_mat = np.asarray([[0, -1], [1, 0]])
    if type(_inpol).__name__ == 'MultiPoint':
        _inpol = _inpol.convex_hull
    if type(_inpol).__name__ == 'Polygon':
        _inpol = np.array(_inpol.boundary.coords)
    _inpol = np.concatenate((_inpol, -_inpol), axis=0)
    _inpol = MultiPoint(_inpol)
    _inpol = _inpol.convex_hull
    _inpol = np.array(_inpol.boundary.coords)

    _dual = np.zeros((len(_inpol), 2))

    for _i in range(len(_inpol) - 1):
        _dual[_i] = _ort_mat @ (_inpol[_i + 1] - _inpol[_i])  # see numpy @
        _dual[_i] = _dual[_i] / (_dual[_i] @ _inpol[_i])
    _dual[-1] = _dual[0]
    return _dual

# Computation initialization


pgn = np.asarray(pts)
pgn = np.concatenate((pgn, -pgn), axis=0)
hull = MultiPoint(pgn)

# Computation

t_tick = time.time()

polr = polar_polygon(hull)

comptime = time.time() - t_tick
print("\n", polr)

# Plotting polar polygon

pgn = np.array(hull.convex_hull.boundary.coords)
bb = 1.2 * max(np.max(pgn), -np.min(pgn), np.max(polr), -np.min(polr))

fig1 = pyplot.figure(num="Polygon and its polar")
ax1 = fig1.add_subplot(111)
ax1.set_xlim(-bb, bb)
ax1.set_ylim(-bb, bb)
ax1.set_aspect(1)
ax1.grid(True, linestyle=":")
ax1.xaxis.set_major_locator(MultipleLocator(1))
ax1.yaxis.set_major_locator(MultipleLocator(1))

ax1.plot(pgn[:, 0], pgn[:, 1], "-", color="black")
ax1.plot(polr[:, 0], polr[:, 1], "-", color="red")
pyplot.show()

# Saving plots to pdf-files

# fig1.savefig('polar.pdf', bbox_inches='tight')

print("Computation time: ", f"{round(comptime, 6):6.5f} sec.")
