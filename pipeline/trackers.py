"""Step 7: where to set down the three laser trackers.

After the object is found and the views are planned, pick 3 floor spots (tracker head at
1.6 m) that see as many planned camera positions as possible:
  * 2-30 m from the camera (AT960 + T-Mac 6-DoF range)
  * clear line of sight through the hangar map AND the coarse model (occupied voxels block)
  * at least 2.5 m from the object and from every planned AMR stop, so nothing drives into
    a tracker stand
Greedy set cover: each next spot adds the most cameras not yet seen by a chosen spot (and
cameras seen by two trackers are a bonus for redundancy).
"""
import numpy as np
from scipy.spatial import cKDTree

from pipeline.search import CoarseModel

HEAD_Z = 1.6


def _los_clear(model, hmap, head, targets, step=0.2):
    """Boolean per target: no occupied voxel and no hangar surface between head and target."""
    d = targets - head
    r = np.linalg.norm(d, axis=1)
    u = d / r[:, None]
    t_h = hmap.raycast(np.repeat(head[None], len(u), 0), u)
    ok = t_h >= r - 0.05
    n = int(r.max() / step) + 1
    s = np.linspace(0.3, 1.0, n)[None, :, None] * (r[:, None, None] - 0.3) / r[:, None, None] * d[:, None, :]
    pts = head + s                                    # (targets, n, 3)
    idx = np.floor((pts - model.origin) / model.voxel).astype(int)
    inside = np.all((idx >= 0) & (idx < model.shape), axis=2)
    occ = np.zeros(inside.shape, bool)
    occ[inside] = model.state[tuple(idx[inside].T)] == CoarseModel.OCCUPIED
    return ok & ~occ.any(axis=1)


def choose_spots(model, hmap, cam_xyz, base_xy, n=3, grid=2.0, rmin=2.0, rmax=30.0,
                 keep_out=2.5, max_targets=400, seed=0):
    rng = np.random.default_rng(seed)
    cams = np.asarray(cam_xyz, float)
    if len(cams) > max_targets:
        cams = cams[rng.choice(len(cams), max_targets, replace=False)]
    lo, hi = hmap.interior_min[:2] + 1.0, hmap.interior_max[:2] - 1.0
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1e-6, grid), np.arange(lo[1], hi[1] + 1e-6, grid))
    cand = np.stack([gx.ravel(), gy.ravel()], 1)
    blockers = np.vstack([model.centers(CoarseModel.OCCUPIED)[:, :2], np.asarray(base_xy, float).reshape(-1, 2)])
    d, _ = cKDTree(blockers).query(cand)
    cand = cand[d > keep_out]
    probe = np.c_[cand, np.full(len(cand), HEAD_Z)]
    cand = cand[hmap.distance_to_structure(probe) > 1.0]
    # keep the candidates closest to the cameras (others mostly out of range anyway)
    dc, _ = cKDTree(cams[:, :2]).query(cand)
    cand = cand[np.argsort(dc)[:300]]
    seen = np.zeros((len(cand), len(cams)), bool)
    for k, c in enumerate(cand):
        head = np.array([c[0], c[1], HEAD_Z])
        r = np.linalg.norm(cams - head, axis=1)
        inr = (r >= rmin) & (r <= rmax)
        if inr.any():
            seen[k, inr] = _los_clear(model, hmap, head, cams[inr])
    chosen, count = [], np.zeros(len(cams), int)
    for _ in range(min(n, len(cand))):
        gain = (seen & (count == 0)).sum(1) + 0.25 * (seen & (count == 1)).sum(1)
        gain[chosen] = -1
        k = int(np.argmax(gain))
        chosen.append(k)
        count += seen[k]
    coverage = float((count > 0).mean()) if len(cams) else 0.0
    return cand[chosen], coverage
