"""Step 6: floor patrol for objects too small or too low for the overview lidars.

Both AMRs drive lanes 2.5 m apart across the floor (one from each long wall towards the
middle) and watch the floor ahead with their two front RealSense D435 (turned 20 deg out,
so together they see a ~2.6 m wide strip within 1.5 m). A depth point counts as "new" if it
sits higher above the hangar floor/structure than k sigma of the D435 depth noise at its
range. New points are clustered; a cluster seen in at least two frames is the object.
The patrol stops as soon as one unit confirms an object (the challenge has one object).

Only the hangar map and sensor data are used.
"""
import numpy as np
import open3d as o3d

from pipeline.search import coarse_model
from sim.poses import transform


def lanes(hmap, spacing=2.5, wall_margin=1.2, step=0.5):
    """Lane centre lines along x, from the south wall to the north wall."""
    lo, hi = hmap.interior_min[:2] + wall_margin, hmap.interior_max[:2] - wall_margin
    ys = np.arange(lo[1], hi[1] + 1e-6, spacing)
    xs = np.arange(lo[0], hi[0] + 1e-6, step)
    return ys, xs


def _base_samples(xy, yaw, fx=1.35, fy=0.91, h=1.32):
    """Probe points on the AMR body (footprint x height) at a pose."""
    c, s = np.cos(yaw), np.sin(yaw)
    pts = []
    for u in np.linspace(-fx / 2, fx / 2, 4):
        for v in np.linspace(-fy / 2, fy / 2, 3):
            for z in (0.1, h / 2, h):
                pts.append((xy[0] + c * u - s * v, xy[1] + s * u + c * v, z))
    return np.array(pts)


def patrol(units, hmap, max_range=1.5, k=4.0, min_height=0.05, eps=0.08, min_points=8,
           on_step=None, keep_frames=40, wall_band=0.3, fixture_band=0.2):
    """units: one or two GroundUnits. Returns (CoarseModel or None, info dict)."""
    ys, xs = lanes(hmap)
    half = len(ys) // 2
    plans = [list(ys[:half]), list(ys[half:][::-1])]          # unit 0 from the south, unit 1 from the north
    if len(units) == 1:
        plans = [list(ys)]
    route = []
    for u, lane_ys in zip(units, plans):
        wp = []
        for i, y in enumerate(lane_ys):
            row = xs if i % 2 == 0 else xs[::-1]
            yaw = 0.0 if i % 2 == 0 else np.pi
            wp += [((x, y), yaw) for x in row]
        route.append(wp)
    # Planner-side safety: skip waypoints where the AMR body would come within 0.3 m of the
    # hangar structure (stairs, columns, door tracks), from the hangar map only.
    for k, wp in enumerate(route):
        probes = np.vstack([_base_samples(xy, yaw) for xy, yaw in wp])
        probes[:, 2] = np.maximum(probes[:, 2], 0.35)          # wheels touch the floor by design
        ok = (hmap.distance_to_structure(probes) > 0.3).reshape(len(wp), -1).all(axis=1)
        route[k] = [w for w, good in zip(wp, ok) if good]
    idx = [0] * len(units)
    hits, frames = [], []          # world points flagged as new, with the frame id they came from
    history = [[] for _ in units]           # recent (origin, points) per unit, for the coarse model
    sigma_fn = units[0].depth_sigma
    fid = 0
    collisions = 0
    holds = [0, 0]
    while any(idx[i] < len(route[i]) for i in range(len(units))):
        # advance the unit that is earlier on the shared clock
        live = [i for i in range(len(units)) if idx[i] < len(route[i])]
        i = min(live, key=lambda j: units[j].agent.t)
        u = units[i]
        (xy, yaw) = route[i][idx[i]]
        idx[i] += 1
        # Something unconfirmed close to the next stop? Stand still and look again (up to 3
        # times) before driving; if it is still there but unconfirmed, skip that stop.
        near_hit = bool(hits) and (np.linalg.norm(np.vstack(hits)[:, :2] - xy, axis=1) < 1.2).any()
        if near_hit and holds[i] < 3:
            holds[i] += 1
            idx[i] -= 1
            u.agent.spend(1.0, "patrol_look_again")
        elif near_hit:
            holds[i] = 0
            continue
        else:
            holds[i] = 0
            if not u.patrol_move(np.array(xy), yaw):
                collisions += 1
                continue                                   # simulator stopped a collision (logged)
        new = []
        for pts_c, est_T in u.depth_capture():
            r = np.linalg.norm(pts_c, axis=1)
            pts_c, r = pts_c[r <= max_range], r[r <= max_range]
            if not len(pts_c):
                continue
            w = transform(est_T, pts_c)
            # ignore the wall bases: door tracks and sills there differ from the STL by a few cm
            inner = np.all((w[:, :2] > hmap.interior_min[:2] + wall_band) & (w[:, :2] < hmap.interior_max[:2] - wall_band), axis=1)
            w, r = w[inner], r[inner]
            history[i] = (history[i] + [(est_T[:3, 3].copy(), w)])[-keep_frames:]
            cand = hmap.distance_to_structure(w) > np.maximum(min_height, k * sigma_fn(r))
            if cand.any():   # stay clear of stairs, columns and wall fixtures: pose error makes them look new
                cand[cand] = hmap.distance_to_fixtures(w[cand]) > fixture_band
            new.append(w[cand])
        new = np.vstack(new) if new else np.zeros((0, 3))
        if on_step is not None:
            on_step(i, xy, yaw, u.agent.t, new)
        if len(new):
            hits.append(new)
            frames.append(np.full(len(new), fid))
        fid += 1
        if not hits:
            continue
        P, F = np.vstack(hits), np.concatenate(frames)
        if len(P) < min_points:
            continue
        lab = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).cluster_dbscan(eps, min_points))
        for c in range(lab.max() + 1):
            m = lab == c
            if len(np.unique(F[m])) >= 2:              # confirmed in two frames
                obj = P[m]
                orig = np.vstack([np.repeat(o[None], len(p), 0) for h in history for o, p in h])
                ends = np.vstack([p for h in history for _, p in h])
                near = np.flatnonzero(np.linalg.norm(ends - obj.mean(0), axis=1) < 3.0)
                if len(near) > 20000:                    # free-space carving is per ray: cap it
                    near = np.random.default_rng(0).choice(near, 20000, replace=False)
                model = coarse_model(obj, orig[near], ends[near], voxel=0.05, pad=0.6)
                model.needs_inspection = True
                return model, {"found_by": u.name, "t": u.agent.t, "frames": fid, "collisions": collisions}
    return None, {"found_by": None, "t": max(x.agent.t for x in units), "frames": fid, "collisions": collisions}
