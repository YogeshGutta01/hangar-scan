"""Step 3: find the unknown object with the fixed overview lidars.

1. Each lidar integrates `seconds` of data (its points come back in its own frame).
2. Points are moved to the world with the lidar's calibrated pose.
3. Change detection: a point is "new" if it is farther than `thresh_m` from every hangar surface.
4. DBSCAN clusters the new points; clusters near the biggest one are merged (large objects
   such as aircraft can fall apart into several clusters).
5. The result is an axis-aligned + oriented bounding box and a coarse voxel model in which
   every voxel is occupied, free (a lidar ray passed through it) or unknown.
"""
from dataclasses import dataclass, field

import numpy as np
import open3d as o3d

from sim.poses import look_at  # noqa: F401  (re-exported for callers placing sensors)
from sim.poses import transform

# Upside-down mount: Mid-360 vertical FOV is -7..+52 deg, so flip it to see -52..+7 deg.
FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


def overview_lidar_poses():
    """Six Mid-360s on brackets on the 12 m catwalk (4 corners + middle of both long walls),
    hung upside down.

    Why six: the Mid-360 range is 40 m (10 % reflectivity) and, hung upside down, it sees
    -52..+7 deg, so it is blind to the floor right below it. Corners alone cannot reach the
    hangar centre (~51 m away); mid-wall lidars alone miss objects tucked under them against
    the wall. Corners + mid long walls see every floor point from at least two lidars.
    The catwalk deck spans 1.5 m in from each inner wall; the brackets hold the lidars 0.3 m
    beyond the deck edge so the deck does not block the view.
    """
    spots = [(-38.2, -34.2), (0.0, -34.2), (38.2, -34.2), (38.2, 34.2), (0.0, 34.2), (-38.2, 34.2)]
    poses = {}
    for i, (x, y) in enumerate(spots):
        T = FLIP.copy()
        T[:3, 3] = (x, y, 12.3)
        poses[f"overview_{i + 1}"] = T
    return poses


@dataclass
class CoarseModel:
    voxel: float
    origin: np.ndarray            # world position of voxel (0,0,0) corner
    shape: tuple
    state: np.ndarray             # int8: 0 unknown, 1 free, 2 occupied
    points: np.ndarray            # object points used to build it (world)
    obb: o3d.geometry.OrientedBoundingBox | None = None
    aabb_min: np.ndarray = field(default_factory=lambda: np.zeros(3))
    aabb_max: np.ndarray = field(default_factory=lambda: np.zeros(3))
    needs_inspection: bool = False

    UNKNOWN, FREE, OCCUPIED = 0, 1, 2

    def centers(self, which: int) -> np.ndarray:
        idx = np.argwhere(self.state == which)
        return self.origin + (idx + 0.5) * self.voxel

    def unknown_near_occupied(self, radius=0.4) -> np.ndarray:
        """Centres of unknown voxels within `radius` of an occupied voxel: where unseen parts
        of the object can be. (Unknown space far from anything seen is lidar shadow or air
        no ray crossed, e.g. high above a large object.)"""
        r = max(1, int(round(radius / self.voxel)))
        g = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1].reshape(3, -1).T
        offsets = g[np.linalg.norm(g, axis=1) <= r]
        occ = np.argwhere(self.state == self.OCCUPIED)
        mask = np.zeros(self.shape, bool)       # sparse dilation: memory stays one bool grid
        hi = np.array(self.shape)
        for off in offsets:
            q = occ + off
            q = q[np.all((q >= 0) & (q < hi), axis=1)]
            t = tuple(q.T)
            mask[t] |= self.state[t] == self.UNKNOWN
        idx = np.argwhere(mask)
        return self.origin + (idx + 0.5) * self.voxel

    def summary(self) -> str:
        n = [int((self.state == k).sum()) for k in (0, 1, 2)]
        size = self.aabb_max - self.aabb_min
        return (f"box {np.round(self.aabb_min, 2).tolist()} -> {np.round(self.aabb_max, 2).tolist()} "
                f"(size {np.round(size, 2).tolist()} m); voxels {self.voxel * 100:.0f} cm: "
                f"{n[2]} occupied, {n[1]} free, {n[0]} unknown; {len(self.points)} pts"
                + ("; NEEDS CLOSE INSPECTION" if self.needs_inspection else ""))


def collect(world, names, seconds: float):
    """All lidar returns in world frame, plus the ray origins (for free-space carving)."""
    pts, origins = [], []
    for n in names:
        cfg = world._sensors[n].cfg
        frames = max(1, int(round(seconds * cfg["frame_rate_hz"])))
        T = world.calibrated_pose[n]
        p = transform(T, world.capture(n, frames=frames))
        pts.append(p)
        origins.append(np.repeat(T[:3, 3][None], len(p), 0))
    return np.vstack(pts), np.vstack(origins)


def detect(hmap, pts, origins, range_sigma=0.02, ang_sigma_deg=0.15, k=4.0,
           eps=0.3, min_points=5, merge_gap_m=3.0, min_cluster=15):
    """Change detection + clustering. Returns the object's points (world).

    A return is "new" if it is farther from every hangar surface than k sigma of its own
    position error. That error grows with range (angular noise), so far points need a larger
    margin; otherwise floor returns at grazing angles show up as false objects.
    """
    r = np.linalg.norm(pts - origins, axis=1)
    keep = hmap.inside(pts) & (r > 3.0)  # drop returns from the lidar's own bracket and guardrail
    pts, origins, r = pts[keep], origins[keep], r[keep]
    sigma = np.sqrt(range_sigma ** 2 + (r * np.radians(ang_sigma_deg)) ** 2)
    d = hmap.distance_to_structure(pts)
    new = pts[d > k * sigma]
    if len(new) < min_cluster:
        return new[:0], keep
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(new))
    labels = np.asarray(pc.cluster_dbscan(eps=eps, min_points=min_points))
    if labels.max() < 0:
        return new[:0], keep
    sizes = np.bincount(labels[labels >= 0])
    if sizes.max() < min_cluster:  # only scattered noise: nothing the lidars can confirm
        return new[:0], keep
    # Merge clusters transitively: any two whose bounding boxes are within merge_gap_m join
    # the same group (an aircraft shows up as fuselage, wings, tail, engines...). Keep the
    # group with the most points.
    ks = [k for k in range(len(sizes)) if sizes[k] >= min_cluster]
    boxes = {k: (new[labels == k].min(0), new[labels == k].max(0)) for k in ks}
    parent = {k: k for k in ks}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            (amin, amax), (bmin, bmax) = boxes[a], boxes[b]
            gap = np.maximum(0, np.maximum(amin - bmax, bmin - amax))
            if np.linalg.norm(gap) <= merge_gap_m:
                parent[find(a)] = find(b)
    groups = {}
    for k in ks:
        groups.setdefault(find(k), []).append(k)
    best = max(groups.values(), key=lambda g: sum(sizes[k] for k in g))
    chosen = np.isin(labels, best)
    return new[chosen], keep


def coarse_model(obj_pts, ray_origins, ray_ends, voxel=0.10, pad=1.0, small_threshold=50):
    """Voxel model in a padded box around the object: occupied / free / unknown."""
    lo = obj_pts.min(0) - pad
    hi = obj_pts.max(0) + pad
    lo[2] = max(lo[2], 0.0)
    shape = tuple(np.ceil((hi - lo) / voxel).astype(int))
    state = np.zeros(shape, np.int8)

    # free space: sample each ray that crosses the box, up to 2 voxels before its hit
    d = ray_ends - ray_origins
    L = np.linalg.norm(d, axis=1)
    u = d / L[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - ray_origins) / u
        t2 = (hi - ray_origins) / u
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    cross = (tmax > np.maximum(tmin, 0)) & (tmin < L)
    for o, uu, a, b, l in zip(ray_origins[cross], u[cross], tmin[cross], tmax[cross], L[cross]):
        s = np.arange(max(a, 0), min(b, l - 2 * voxel), voxel / 2)
        if len(s):
            idx = np.floor((o + s[:, None] * uu - lo) / voxel).astype(int)
            ok = np.all((idx >= 0) & (idx < shape), axis=1)
            state[tuple(idx[ok].T)] = CoarseModel.FREE

    idx = np.floor((obj_pts - lo) / voxel).astype(int)
    ok = np.all((idx >= 0) & (idx < shape), axis=1)
    state[tuple(idx[ok].T)] = CoarseModel.OCCUPIED

    m = CoarseModel(voxel, lo, shape, state, obj_pts)
    m.aabb_min, m.aabb_max = obj_pts.min(0), obj_pts.max(0)
    if len(obj_pts) >= 4:
        try:
            m.obb = o3d.geometry.OrientedBoundingBox.create_from_points(o3d.utility.Vector3dVector(obj_pts))
        except RuntimeError:
            m.obb = None
    m.needs_inspection = len(obj_pts) < small_threshold
    return m


def find_object(world, hmap, seconds=10.0, voxel=0.10):
    names = list(overview_lidar_poses())
    pts, origins = collect(world, names, seconds)
    cfg = world.sensor_cfgs["overview_lidar"]
    obj, _ = detect(hmap, pts, origins, cfg["range_noise_m_1sigma"], cfg["angular_noise_deg_1sigma"])
    if len(obj) == 0:
        # Too small (or too low) for the overview lidars. Step 6 sends the ground units on a
        # floor patrol with their cameras instead.
        return None, pts
    near = np.linalg.norm(pts - obj.mean(0), axis=1) < np.linalg.norm(obj.max(0) - obj.min(0)) + 5
    model = coarse_model(obj, origins[near], pts[near], voxel=voxel)
    return model, pts
