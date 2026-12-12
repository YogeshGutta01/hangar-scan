"""Step 4 view plan: fixed shells around the coarse model's bounding box.

Camera positions sit `standoff` m outside the box on rings at several heights, looking at
the nearest point of the box; plus a ring of top-down views if the arm can reach above.
Step 6 replaces this with coverage-driven view planning.
"""
import numpy as np

from sim.poses import look_at


def shell_views(model, standoff=1.0, spacing=0.5, max_cam_z=2.6, min_cam_z=0.25):
    lo, hi = model.aabb_min.copy(), model.aabb_max.copy()
    lo[2] = 0.0
    views = []
    # side rings
    zs = np.arange(min_cam_z, min(hi[2] + 0.3, max_cam_z) + 1e-6, 0.5)
    for z in zs:
        per = _rect_perimeter(lo[:2] - standoff, hi[:2] + standoff, spacing)
        for p in per:
            eye = np.array([p[0], p[1], z])
            tgt = np.clip(eye, lo, hi)
            tgt[2] = np.clip(z, lo[2] + 0.05, hi[2])
            if np.linalg.norm(tgt - eye) < 0.5:
                continue
            views.append(look_at(eye, tgt))
    # top views (only if the camera can get standoff above the top)
    if hi[2] + standoff <= max_cam_z:
        z = hi[2] + standoff
        for x in np.arange(lo[0], hi[0] + 1e-6, spacing):
            for y in np.arange(lo[1], hi[1] + 1e-6, spacing):
                views.append(look_at((x - 0.3, y, z), (x, y, hi[2])))
    return views


def _rect_perimeter(a, b, step):
    pts = []
    for x in np.arange(a[0], b[0], step):
        pts.append((x, a[1]))
    for y in np.arange(a[1], b[1], step):
        pts.append((b[0], y))
    for x in np.arange(b[0], a[0], -step):
        pts.append((x, b[1]))
    for y in np.arange(b[1], a[1], -step):
        pts.append((a[0], y))
    return np.array(pts)
