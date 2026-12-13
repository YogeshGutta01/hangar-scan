"""Scanner station planning (Leica RTC360 on the two ground units and on the crane head).

Input: the coarse model from the overview lidars (occupied voxels + unknown voxels next to
them, i.e. surface that is there but not seen yet) and the hangar map. Nothing else.

1. Targets: occupied voxels and unknown voxels next to occupied ones, thinned to 30 cm.
2. Candidates:
   * floor: a 2.5 m grid around the object, scanner at the lowest and highest lift
     position, wherever the unit (incl. the raised column) clears everything sensed;
   * crane: a 4 m grid over the object, head at its highest allowed height (no hoisting).
3. Visibility: a ray from the candidate to each target against the hangar + the coarse
   model (occupied and unknown voxels block the view). A target counts as covered only
   within the range where the chosen resolution setting keeps the point spacing near 3 mm
   (the judges' coverage distance): 9 m at "6 mm @ 10 m" (60 s), 18 m at "3 mm @ 10 m"
   (183 s). Each spot is offered at both settings.
4. Phase 2 (update()): after the first scans, the space under the aircraft that the coarse
   model never saw is checked against the scans, and the remaining targets get more stations.
5. Greedy set cover: take the station that sees the most not-yet-seen targets per second
   of work, until new stations add under 0.3 % of the targets.
"""
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from pipeline.search import CoarseModel

MAX_RANGE = 18.0
# RTC360 resolution setting (mm @ 10 m) -> range within which its point spacing stays at or
# under ~5 mm, i.e. the range where a station counts as covering a target at 3 mm.
GOOD_RANGE = {3: 18.0, 6: 9.0}


def _voxel_mesh(centers, size):
    """Axis-aligned cubes as one triangle mesh (for occlusion tests)."""
    if len(centers) == 0:
        return None
    v = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * size
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    V = (centers[:, None, :] + v[None]).reshape(-1, 3)
    F = (f[None] + 8 * np.arange(len(centers))[:, None, None]).reshape(-1, 3)
    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3d.core.Tensor(V.astype(np.float32))
    m.triangle.indices = o3d.core.Tensor(F.astype(np.int32))
    return m


def _thin(pts, cell):
    if len(pts) == 0:
        return pts
    k = np.floor(pts / cell).astype(np.int64)
    _, i = np.unique(k, axis=0, return_index=True)
    return pts[np.sort(i)]


class StationPlanner:
    def __init__(self, model: CoarseModel, hmap, unit, crane, target_cell=0.30, occluder_cell=0.20, n_ground=2):
        self.model, self.hmap, self.unit, self.crane = model, hmap, unit, crane
        self.n_ground = n_ground
        self.target_cell, self.occluder_cell = target_cell, occluder_cell
        occ = model.centers(CoarseModel.OCCUPIED)
        unk = model.unknown_near_occupied(0.6)
        self.obstacles = np.vstack([occ, unk]) if len(unk) else occ
        self.targets = _thin(self.obstacles, target_cell)
        self.scan_pts = None          # phase 2: registered scanner points (10 cm thinned)
        self.reach = None             # optional (grid, mask): floor spots must be drivable to
        self._build()

    def _build(self):
        self.tree3 = cKDTree(self.obstacles) if len(self.obstacles) else None
        occl = _thin(self.obstacles, self.occluder_cell)
        self.scene = o3d.t.geometry.RaycastingScene()
        hm = o3d.t.geometry.TriangleMesh()
        hm.vertex.positions = o3d.core.Tensor(np.asarray(self.hmap.mesh.vertices, np.float32))
        hm.triangle.indices = o3d.core.Tensor(np.asarray(self.hmap.mesh.faces, np.int32))
        self.scene.add_triangles(hm)
        vm = _voxel_mesh(occl, self.occluder_cell)
        if vm is not None:
            self.scene.add_triangles(vm)

    def carve(self, rays, samples=128, stop_short=0.15, chunk=50_000):
        """Free-space carving (as in OctoMap): every voxel a scanner ray passed through on
        its way to a return is empty. rays: list of (origin, world points). Updates the
        coarse model's UNKNOWN voxels to FREE; OCCUPIED voxels are never cleared."""
        m = self.model
        shape = np.array(m.shape)
        n_free = 0
        f = (np.arange(samples) + 0.5) / samples
        for o, pts in rays:
            for i in range(0, len(pts), chunk):
                q = pts[i:i + chunk]
                d = q - o
                L = np.linalg.norm(d, axis=1)
                keep = L > 0.3
                d, L = d[keep], L[keep]
                tmax = (L - stop_short) / L
                s = o + d[:, None, :] * (f[None, :, None] * tmax[:, None, None])
                idx = np.floor((s.reshape(-1, 3) - m.origin) / m.voxel).astype(np.int64)
                ok = np.all((idx >= 0) & (idx < shape), axis=1)
                idx = idx[ok]
                st = m.state[idx[:, 0], idx[:, 1], idx[:, 2]]
                idx = idx[st == CoarseModel.UNKNOWN]
                m.state[idx[:, 0], idx[:, 1], idx[:, 2]] = CoarseModel.FREE
                n_free += len(idx)
        return n_free

    def update(self, scan_pts, seen_radius=0.15):
        """Phase 2: add what the first scans saw (registered points, world frame). They become
        obstacles and occluders; targets within 15 cm of a scanned point are done, so what is
        left is the surface nobody has scanned yet."""
        p = _thin(np.asarray(scan_pts, float), 0.10)
        p = p[self.hmap.distance_to_structure(p) > 0.05]     # floor / walls are not obstacles
        self.scan_pts = p
        self.scan_tree2 = cKDTree(p[:, :2])
        d, _ = cKDTree(p).query(self.targets, distance_upper_bound=seen_radius)
        self.targets = self.targets[~np.isfinite(d)]
        self.obstacles = np.vstack([self.obstacles, p])
        self._build()
        return len(self.targets)

    def column_known(self, xy, top, margin=0.5):
        """Is the space the unit + raised column will occupy known to be empty? (The sensed-
        geometry test in floor_ok handles what is there; this handles what was never seen.)
        Every coarse-model voxel in the column's cylinder must be observed free: by the
        overview lidars (phase 1) or carved by the laser scans' rays (phase 2, carve())."""
        m = self.model
        r = np.hypot(self.unit.fx, self.unit.fy) / 2
        ring = [(0, 0)] + [(r * np.cos(a), r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        zs = np.arange(0.3, top + margin, m.voxel)
        q = np.array([[xy[0] + dx, xy[1] + dy, z] for dx, dy in ring for z in zs])
        idx = np.floor((q - m.origin) / m.voxel).astype(int)
        inside = np.all((idx >= 0) & (idx < np.array(m.shape)), axis=1)
        return bool(not inside.any() or not (m.state[tuple(idx[inside].T)] == CoarseModel.UNKNOWN).any())

    # -- safety (planner side: only sensed geometry) -------------------------------------
    def floor_ok(self, xy, top, margin=0.5, vmargin=0.3):
        """The unit's footprint, column and scanner up to `top` clear everything sensed
        (occupied + unknown near occupied) by `margin`, and the hangar structure."""
        u = self.unit
        r = np.hypot(u.fx, u.fy) / 2 + margin
        if self.tree3 is not None:
            near = self.tree3.query_ball_point([xy[0], xy[1], top / 2], r=np.hypot(r, top / 2 + margin))
            if near:
                p = self.obstacles[near]
                hit = (np.hypot(p[:, 0] - xy[0], p[:, 1] - xy[1]) < r) & (p[:, 2] < top + vmargin)
                if hit.any():
                    return False
        if not self.column_known(xy, top, vmargin):
            return False
        probe = np.array([[xy[0] + dx, xy[1] + dy, z] for dx in (-r, 0, r) for dy in (-r, 0, r)
                          for z in (0.3, top / 2, top)])
        return bool((self.hmap.distance_to_fixtures(probe) > margin).all() and self.hmap.inside(probe).all())

    # -- candidates -------------------------------------------------------------------------
    def floor_candidates(self, step=2.5, pad=8.0):
        lo = np.maximum(self.model.aabb_min[:2] - pad, self.hmap.interior_min[:2] + 1.5)
        hi = np.minimum(self.model.aabb_max[:2] + pad, self.hmap.interior_max[:2] - 1.5)
        out = []
        z_lo, z_hi = self.unit.scanner_z_range
        for x in np.arange(lo[0], hi[0] + 1e-6, step):
            for y in np.arange(lo[1], hi[1] + 1e-6, step):
                if self.reach is not None:
                    g, m = self.reach
                    i, j = g.ij((x, y))
                    if not m[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].any():
                        continue
                if self.floor_ok((x, y), z_lo + 0.13):
                    out.append(("floor", np.array([x, y, z_lo]), 0.0))
                    if self.floor_ok((x, y), z_hi + 0.13):
                        out.append(("floor", np.array([x, y, z_hi]), self.unit.stroke))
        return out

    def crane_candidates(self, step=4.0, pad=4.0, clear=1.5):
        """The crane head stays at its highest allowed height (no hoisting between stations:
        the hoist is the slowest axis, ~0.08 m/s) and moves on bridge + trolley only. A spot
        is used if everything sensed below it is at least `clear` lower."""
        if self.crane is None:
            return []
        lo, hi = self.model.aabb_min[:2] - pad, self.model.aabb_max[:2] + pad
        z = self.crane.max_z
        out = []
        for x in np.arange(lo[0], hi[0] + 1e-6, step):
            for y in np.arange(lo[1], hi[1] + 1e-6, step):
                top = 0.0
                if self.tree3 is not None:
                    near = self.tree3.query_ball_point([x, y, self.model.aabb_max[2] / 2],
                                                       r=np.hypot(1.0, self.model.aabb_max[2] / 2 + 1))
                    p = self.obstacles[near] if near else np.zeros((0, 3))
                    p = p[np.hypot(p[:, 0] - x, p[:, 1] - y) < 1.0]
                    top = p[:, 2].max() if len(p) else 0.0
                if z - top < clear or not self.crane.can_reach((x, y, z)):
                    continue
                q = np.array([[x, y, z], [x, y, z + 0.6]])
                if (self.hmap.distance_to_structure(q) > 1.0).all():
                    out.append(("crane", np.array([x, y, z]), 0.0))
        return out

    # -- visibility + greedy cover ---------------------------------------------------------
    def visible(self, origin, max_range=MAX_RANGE):
        d = self.targets - origin
        L = np.linalg.norm(d, axis=1)
        ok = (L < max_range) & (L > 0.6)
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            return idx
        u = d[idx] / L[idx, None]
        rays = np.hstack([np.repeat(origin[None], len(idx), 0), u]).astype(np.float32)
        t = self.scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        return idx[t >= L[idx] - self.occluder_cell * 0.9]

    def plan(self, min_gain=0.003, only=None, budget_s=None):
        base = self.floor_candidates() + ([] if only == "floor" else self.crane_candidates())
        if not base or len(self.targets) == 0:
            return [], {"targets": len(self.targets), "candidates": 0, "seen": 0.0, "coverable": 0.0}
        cands, vis = [], []
        for k, p, e in base:                      # each spot at each resolution setting
            v = self.visible(p, max(GOOD_RANGE.values()))
            L = np.linalg.norm(self.targets[v] - p, axis=1)
            for res, rng in GOOD_RANGE.items():
                cands.append((k, p, e, res))
                vis.append(v[L < rng])
        seen = np.zeros(len(self.targets), bool)
        chosen = []
        lift_s = self.unit.stroke / self.unit.lift_speed
        cost = np.array([self.unit.scan_times[res] + (2 * lift_s if e > 0 else 0) + (60 if k == "crane" else 30)
                         for k, _, e, res in cands])
        is_crane = np.array([k == "crane" for k, *_ in cands])
        # Balance the work: two ground units share the floor stations, one crane head does
        # its own. A station costs more the further its agent is ahead of the other.
        load = {"floor": 0.0, "crane": 0.0}
        n_agents = {"floor": float(self.n_ground), "crane": 1.0}
        while True:
            gains = np.array([(~seen[v]).sum() for v in vis], float)
            if gains.max() < min_gain * len(self.targets):
                break
            per = {k: load[k] / n_agents[k] for k in load}
            if self.crane is None or only == "floor":
                pen = np.ones(len(cands))
            else:
                ahead_c = max(0.0, per["crane"] - per["floor"])
                ahead_f = max(0.0, per["floor"] - per["crane"])
                pen = np.where(is_crane, 1 + ahead_c / 300.0, 1 + ahead_f / 300.0)
            j = int(np.argmax(gains / (cost * pen)))
            if gains[j] < min_gain * len(self.targets):
                break
            if budget_s is not None and sum(load.values()) + cost[j] > budget_s:
                break
            seen[vis[j]] = True
            chosen.append(cands[j])
            load["crane" if is_crane[j] else "floor"] += cost[j]
        coverable = np.zeros(len(self.targets), bool)
        for v in vis:
            coverable[v] = True
        return chosen, {"targets": len(self.targets), "candidates": len(cands),
                        "seen": float(seen.mean()), "coverable": float(coverable.mean())}


def order_route(start_xy, pts):
    """Nearest-neighbour tour from start_xy (stations at the same spot stay together)."""
    left = list(range(len(pts)))
    cur, out = np.asarray(start_xy, float), []
    while left:
        k = min(left, key=lambda i: np.linalg.norm(pts[i][:2] - cur))
        out.append(k)
        cur = pts[k][:2]
        left.remove(k)
    return out


def split_floor(stations, starts):
    """Two ground units: split the floor stations into two halves along the object's long
    axis (k-means with 2 centres), each unit takes the half nearer to where it starts."""
    if len(starts) == 1:
        return [list(stations)]
    if not stations:
        return [], []
    P = np.array([p[:2] for _, p, *_ in stations])
    c = np.array([P.min(0), P.max(0)], float)
    for _ in range(20):
        lab = np.argmin(np.linalg.norm(P[:, None] - c[None], axis=2), axis=1)
        for k in range(2):
            if (lab == k).any():
                c[k] = P[lab == k].mean(0)
    # balance the work: move the stations nearest the other centre until the halves differ by <= 1
    while abs((lab == 0).sum() - (lab == 1).sum()) > 1:
        big = 0 if (lab == 0).sum() > (lab == 1).sum() else 1
        i = np.flatnonzero(lab == big)
        k = i[np.argmin(np.linalg.norm(P[i] - c[1 - big], axis=1))]
        lab[k] = 1 - big
    if np.linalg.norm(c[0] - starts[0]) + np.linalg.norm(c[1] - starts[1]) > \
            np.linalg.norm(c[1] - starts[0]) + np.linalg.norm(c[0] - starts[1]):
        lab = 1 - lab
    return [s for s, l in zip(stations, lab) if l == 0], [s for s, l in zip(stations, lab) if l == 1]
