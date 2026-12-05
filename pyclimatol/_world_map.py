"""
pyclimatol/_world_map.py - Lightweight embedded world borders/coastlines renderer.

Uses Natural Earth 1:50m (public domain) world polylines matching R maps::map('world')
with zero external geographic dependencies (pure NumPy + Matplotlib LineCollection).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

import numpy as np


_DATA_PATH = Path(__file__).resolve().parent / "data" / "world_borders.npz"


@lru_cache(maxsize=1)
def _load_world_borders() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load world border polylines (lon, lat, starts, bbox) once and cache."""
    if not _DATA_PATH.is_file():
        empty_f = np.empty(0, dtype=np.float32)
        empty_i = np.zeros(1, dtype=np.int32)
        empty_b = np.empty((0, 4), dtype=np.float32)
        return empty_f, empty_f, empty_i, empty_b
    with np.load(_DATA_PATH) as z:
        return (
            np.asarray(z["lon"], dtype=np.float32),
            np.asarray(z["lat"], dtype=np.float32),
            np.asarray(z["starts"], dtype=np.int32),
            np.asarray(z["bbox"], dtype=np.float32),
        )


def draw_world_borders(
    ax,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    color: str = "#666666",
    linewidth: float = 0.75,
    zorder: float = 1.5,
) -> bool:
    """
    Draw world coastline and country boundary polylines intersecting (xlim, ylim).

    Returns True if any border segments were added to the axes, False otherwise.
    """
    lon, lat, starts, bbox = _load_world_borders()
    if bbox.shape[0] == 0:
        return False

    x0, x1 = float(xlim[0]), float(xlim[1])
    y0, y1 = float(ylim[0]), float(ylim[1])
    # Select polylines whose bounding box intersects the map viewport
    mask = (bbox[:, 2] >= x0) & (bbox[:, 0] <= x1) & (bbox[:, 3] >= y0) & (bbox[:, 1] <= y1)
    idxs = np.where(mask)[0]
    if idxs.size == 0:
        return False

    segments: List[np.ndarray] = []
    for k in idxs:
        s0 = int(starts[k])
        s1 = int(starts[k + 1])
        if s1 - s0 >= 2:
            segments.append(np.column_stack((lon[s0:s1], lat[s0:s1])))

    if not segments:
        return False

    from matplotlib.collections import LineCollection

    lc = LineCollection(segments, colors=color, linewidths=linewidth, zorder=zorder)
    ax.add_collection(lc)
    return True
