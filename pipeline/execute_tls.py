"""Drive the units to their scanner stations and scan.

Ground units follow an A* path on a 0.5 m floor grid. Blocked cells come only from what the
pipeline knows: the hangar map and the coarse model (occupied + unknown voxels low enough to
hit the unit with its column down). The path is string-pulled into straight segments; the
simulator checks the unit's true body every 0.25 m along each segment and at every scan, and logs any contact (rule 17).
"""
import heapq

import numpy as np
from scipy.spatial import cKDTree

from pipeline.stitch_basic import compact


class FloorGrid:
    def __init__(self, hmap, obstacles, unit, cell=0.5, margin=0.35, known=None):
        self.cell, self.lo = cell, hmap.interior_min[:2]
        n = np.ceil((hmap.interior_max[:2] - self.lo) / cell).astype(int)
        self.shape = tuple(n)
        g = np.stack(np.meshgrid(np.arange(n[0]), np.arange(n[1]), indexing="ij"), -1).reshape(-1, 2)
        xy = self.lo + (g + 0.5) * cell
        r = np.hypot(unit.fx, unit.fy) / 2 + margin
        blocked = np.zeros(len(xy), bool)
        for z in (0.3, 1.0, unit.body_top):
            blocked |= hmap.distance_to_fixtures(np.c_[xy, np.full(len(xy), z)]) < r
        low = obstacles[obstacles[:, 2] < unit.body_top + margin] if len(obstacles) else obstacles
        if len(low):
            d, _ = cKDTree(low[:, :2]).query(xy)
            blocked |= d < r
        if known is not None:                       # never drive into space nobody has seen
            for k in np.flatnonzero(~blocked):
                if not known(xy[k], unit.body_top):
                    blocked[k] = True
        self.blocked = blocked.reshape(self.shape)

    def reachable(self, starts):
        """Cells reachable (8-connected, unblocked) from any of the start xy positions."""
        from collections import deque
        seen = np.zeros(self.shape, bool)
        q = deque()
        for xy in starts:
            c = self.ij(xy)
            seen[c] = True
            q.append(c)
        while q:
            c = q.popleft()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    n = (c[0] + dx, c[1] + dy)
                    if 0 <= n[0] < self.shape[0] and 0 <= n[1] < self.shape[1] and not seen[n] and not self.blocked[n]:
                        seen[n] = True
                        q.append(n)
        return seen

    def ij(self, xy):
        return tuple(np.clip(np.floor((np.asarray(xy) - self.lo) / self.cell).astype(int), 0, np.array(self.shape) - 1))

    def xy(self, ij):
        return self.lo + (np.array(ij) + 0.5) * self.cell

    def path(self, a, b):
        """A* (8-connected) from xy a to xy b; the end cells may be blocked (the unit is there /
        the station was checked separately). Returns a list of xy waypoints or None."""
        s, g = self.ij(a), self.ij(b)
        if s == g:
            return [np.asarray(b, float)]
        nbr = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        openq = [(0.0, s)]
        cost, prev = {s: 0.0}, {}
        while openq:
            _, c = heapq.heappop(openq)
            if c == g:
                out = [c]
                while out[-1] in prev:
                    out.append(prev[out[-1]])
                pts = [self.xy(k) for k in out[::-1][1:-1]] + [np.asarray(b, float)]
                return pts
            for dx, dy in nbr:
                n = (c[0] + dx, c[1] + dy)
                if not (0 <= n[0] < self.shape[0] and 0 <= n[1] < self.shape[1]):
                    continue
                if self.blocked[n] and n != g:
                    continue
                nc = cost[c] + np.hypot(dx, dy)
                if nc < cost.get(n, np.inf):
                    cost[n], prev[n] = nc, c
                    heapq.heappush(openq, (nc + np.hypot(g[0] - n[0], g[1] - n[1]), n))
        return None

    def line_free(self, a, b):
        n = int(np.ceil(np.linalg.norm(np.asarray(b) - a) / (self.cell / 2))) + 1
        for t in np.linspace(0, 1, n)[1:-1]:
            if self.blocked[self.ij(np.asarray(a) + t * (np.asarray(b) - a))]:
                return False
        return True

    def smooth(self, start, path):
        """String-pull the A* path: keep only the waypoints needed for straight, free segments."""
        out, cur, i = [], np.asarray(start, float), 0
        while i < len(path):
            j = len(path) - 1
            while j > i and not self.line_free(cur, path[j]):
                j -= 1
            out.append(path[j])
            cur, i = path[j], j + 1
        return out


def _in_box(world_pts, roi):
    return np.all((world_pts >= roi[0]) & (world_pts <= roi[1]), axis=1)


def _hook_points(pts, T, roi, n=20000, rng=np.random.default_rng(0)):
    """Points inside the region of interest (world frame, estimated pose) for the viewer."""
    if len(pts) > 40 * n:
        pts = pts[rng.integers(0, len(pts), 40 * n)]
    w = pts @ T[:3, :3].T + T[:3, 3]
    w = w[_in_box(w, roi) & (w[:, 2] > 0.05)]           # drop the floor (hangar map: z = 0)
    if len(w) > n:
        w = w[rng.choice(len(w), n, replace=False)]
    return (w - T[:3, 3]) @ T[:3, :3]                  # back to sensor frame for the hook


def scan_floor(unit, stations, grid, roi, on_capture=None, on_move=None):
    caps, skipped = [], {"no_path": 0, "collision": 0}
    for _, p, ext, res in stations:
        path = grid.path(unit.base_xy, p[:2])
        if path is None:
            skipped["no_path"] += 1
            continue
        ok = True
        for wp in grid.smooth(unit.base_xy, path):
            d = wp - unit.base_xy
            if np.linalg.norm(d) < 1e-3:
                continue
            yaw = float(np.arctan2(d[1], d[0]))
            if not unit.drive_segment(wp, yaw):        # simulator: contact detected and logged
                ok = False
                skipped["collision"] += 1
                break
            if on_move is not None:
                on_move(unit.name, unit.base_xy, unit.base_yaw, unit.agent.t)
        if not ok:
            continue
        r = unit.scan(ext, roi=roi, res=res)
        if r is None:
            skipped["collision"] += 1
            continue
        pts, est_T = r
        caps.append((compact(pts), est_T, "odometry"))
        if on_capture is not None:
            on_capture(_hook_points(pts, est_T, roi), est_T, unit.base_xy, unit.base_yaw, unit.agent.t, res=res,
                       ext=float(ext), dur=unit.scan_times[res], lift_s=float(ext) / unit.lift_speed)
    return caps, skipped


def scan_crane(crane, stations, travel_z, roi, on_capture=None):
    caps, skipped = [], {"collision": 0}
    for _, p, _, res in stations:
        if not crane.move_to(p, travel_z=travel_z(crane.pos, p) if travel_z else None):
            skipped["collision"] += 1
            continue
        pts, est_T = crane.scan(roi=roi, res=res)
        caps.append((compact(pts), est_T, "crane_encoders"))
        if on_capture is not None:
            on_capture(_hook_points(pts, est_T, roi), est_T, p, crane.agent.t, res=res, dur=crane.scan_times[res])
    return caps, skipped
