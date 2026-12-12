"""Step 6: top-down views for the crane sensor head (Zivid 2+ L110 looking straight down).

From the coarse model we build a height map on a 10 cm grid:
  * surface top = highest OCCUPIED voxel in each column (where there is something to scan)
  * clearance top = highest occupied voxel OR unknown voxel within 0.4 m of one (what the head must stay above)
Camera stations sit on a grid with ~30 % overlap of the L110 footprint (1.09 x 0.85 m at
1.1 m). Each station's height is the highest seen surface in its field of view plus the
1.1 m standoff, raised if needed so the head clears everything (incl. unknown space) 0.5 m
below it. The head steps down in terraces over lower parts.
Stations are ordered in a boustrophedon so the crane travels as little as possible.
"""
import numpy as np

from pipeline.search import CoarseModel


def height_maps(model: CoarseModel, cell=0.10, unknown_margin=0.4):
    occ = model.centers(CoarseModel.OCCUPIED)
    unk = model.unknown_near_occupied(unknown_margin)
    lo = model.aabb_min[:2] - 1.0
    shape = tuple(np.ceil((model.aabb_max[:2] + 1.0 - lo) / cell).astype(int) + 1)
    surf = np.full(shape, -np.inf)
    clear = np.full(shape, -np.inf)
    for pts, grid in ((occ, surf), (occ, clear), (unk, clear)):
        if len(pts):
            ij = np.floor((pts[:, :2] - lo) / cell).astype(int)
            np.maximum.at(grid, (ij[:, 0], ij[:, 1]), pts[:, 2] + model.voxel / 2)
    return lo, cell, surf, clear


def crane_views(model: CoarseModel, crane, standoff=1.10, overlap=0.3, fov=(1.09, 0.85),
                head=(0.8, 0.6), head_clearance=0.5):
    lo, cell, surf, clear = height_maps(model)
    sx, sy = fov[0] * (1 - overlap), fov[1] * (1 - overlap)
    xs = np.arange(model.aabb_min[0] + sx / 2, model.aabb_max[0] + sx / 2, sx)
    ys = np.arange(model.aabb_min[1] + sy / 2, model.aabb_max[1] + sy / 2, sy)
    stations = []
    for j, y in enumerate(ys):
        row = []
        for x in xs:
            fx = _window(lo, cell, surf.shape, x, y, fov[0] / 2, fov[1] / 2)
            if not np.isfinite(surf[fx]).any():
                continue                                    # nothing seen under this footprint
            hx = _window(lo, cell, surf.shape, x, y, head[0] / 2 + 0.3, head[1] / 2 + 0.3)
            c = clear[hx][np.isfinite(clear[hx])]
            surface_top = surf[fx][np.isfinite(surf[fx])].max()
            # standoff from the highest seen surface in view; the head itself only has to
            # clear what could still be there (occupied or unknown) right under it, with the same margin the safety check uses
            z = max(surface_top + standoff, (c.max() if len(c) else -np.inf) + head_clearance)
            if crane.can_reach((x, y, z)):
                row.append((x, y, z))
        stations += row if j % 2 == 0 else row[::-1]

    def travel_z(a, b, margin=0.5):
        """Lowest safe height for the head to move straight from station a to b."""
        n = max(2, int(np.linalg.norm(np.subtract(b[:2], a[:2])) / cell) + 1)
        tops = [-np.inf]
        for t in np.linspace(0, 1, n):
            p = np.asarray(a[:2]) + t * (np.asarray(b[:2]) - np.asarray(a[:2]))
            w = clear[_window(lo, cell, clear.shape, p[0], p[1], head[0] / 2 + 0.3, head[1] / 2 + 0.3)]
            if np.isfinite(w).any():
                tops.append(w[np.isfinite(w)].max())
        return max(tops) + margin

    return np.array(stations).reshape(-1, 3), travel_z


def _window(lo, cell, shape, x, y, hx, hy):
    i0, i1 = int((x - hx - lo[0]) / cell), int(np.ceil((x + hx - lo[0]) / cell))
    j0, j1 = int((y - hy - lo[1]) / cell), int(np.ceil((y + hy - lo[1]) / cell))
    return (slice(max(i0, 0), min(i1, shape[0])), slice(max(j0, 0), min(j1, shape[1])))
