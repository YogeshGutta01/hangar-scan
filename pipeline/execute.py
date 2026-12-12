"""Run a list of camera views with one ground unit.

The PLANNER decides what is safe only from what it has sensed: the hangar map and the
coarse model (occupied AND unknown voxels count as obstacles). The simulator separately
checks every executed move against the truth and logs any collision.
"""
import numpy as np
from scipy.spatial import cKDTree

from pipeline.search import CoarseModel
from pipeline.stitch_basic import compact


class ClearanceMap:
    """Obstacles = occupied voxels + unknown voxels within 0.4 m of them (where hidden parts of
    the object could be). Unknown floor further out is lidar shadow; the AMR's own safety
    scanners and depth cameras cover that while it drives (modelled as clear in Step 4)."""

    def __init__(self, model: CoarseModel, hmap, clearance=0.3, unknown_margin=0.4):
        occ = model.centers(CoarseModel.OCCUPIED)
        unk = model.unknown_near_occupied(unknown_margin)
        obst = np.vstack([occ, unk])
        self.tree = cKDTree(obst) if len(obst) else None
        self.hmap, self.clear = hmap, clearance
        self.half_voxel = model.voxel * 0.87
        # 2D map of anything low enough to hit the AMR body (1.32 m incl. lift and folded arm).
        # Seen surfaces up to 0.6 m above the body count too: the underside of an engine or a
        # belly below them is usually in lidar shadow.
        low = np.vstack([occ[occ[:, 2] < self.BODY_TOP + 0.6], unk[unk[:, 2] < self.BODY_TOP + clearance]])
        # Overhangs: a column with something seen above it is only drivable if the space under
        # it (from 0.25 m up to the body top + clearance) was seen FREE. Under an engine or a
        # wing root the lidars usually see nothing, so the AMR must not go there.
        v = model.voxel
        kz0 = int(np.ceil((0.25 - model.origin[2]) / v))
        kz1 = int(np.ceil((self.BODY_TOP + clearance - model.origin[2]) / v))
        has_occ = (model.state == CoarseModel.OCCUPIED).any(axis=2)
        unseen_low = (model.state[:, :, max(kz0, 0):max(kz1, 1)] != CoarseModel.FREE).any(axis=2)
        cols = np.argwhere(has_occ & unseen_low)
        cols_xy = model.origin[:2] + (cols + 0.5) * v
        low2 = np.vstack([low[:, :2], cols_xy]) if len(cols_xy) else low[:, :2]
        self.low2d = cKDTree(low2) if len(low2) else None

    BODY_TOP = 1.32

    def body_ok(self, xy, yaw, fx=1.35, fy=0.91, step=0.1):
        """Whole AMR footprint (10 cm grid) clear of low obstacles by `clearance`."""
        if self.low2d is None:
            return True
        u, v = np.meshgrid(np.arange(-fx / 2, fx / 2 + 1e-6, step), np.arange(-fy / 2, fy / 2 + 1e-6, step))
        c, s = np.cos(yaw), np.sin(yaw)
        pts = np.stack([xy[0] + c * u.ravel() - s * v.ravel(), xy[1] + s * u.ravel() + c * v.ravel()], 1)
        d, _ = self.low2d.query(pts)
        return bool((d > self.clear + self.half_voxel).all())

    def ok_points(self, pts):
        lifted = pts.copy()
        lifted[:, 2] = np.maximum(lifted[:, 2], self.clear + 0.05)  # wheels touch the floor by design
        ok = self.hmap.distance_to_structure(lifted) > self.clear
        if self.tree is not None:
            d, _ = self.tree.query(pts)
            ok &= d > self.clear + self.half_voxel
        return ok


def _base_samples(xy, yaw, fx=1.35, fy=0.91, h=1.32):
    c, s = np.cos(yaw), np.sin(yaw)
    pts = []
    for u in np.linspace(-fx / 2, fx / 2, 4):
        for v in np.linspace(-fy / 2, fy / 2, 3):
            for z in (0.1, h / 2, h):
                pts.append((xy[0] + c * u - s * v, xy[1] + s * u + c * v, z))
    return np.array(pts)


def scan_with_ground_unit(unit, views, model, hmap, min_drive_m=0.3, on_capture=None):
    cmap = ClearanceMap(model, hmap)
    captures, skipped = [], {"reach": 0, "planner_unsafe": 0, "collision": 0}
    for cam_T in views:
        xy, yaw = unit.base_for(cam_T)
        if not unit.reachable(cam_T, xy):
            skipped["reach"] += 1
            continue
        probe = np.vstack([_base_samples(xy, yaw), cam_T[:3, 3][None]])
        if not cmap.ok_points(probe).all() or not cmap.body_ok(xy, yaw):
            skipped["planner_unsafe"] += 1
            continue
        if np.linalg.norm(xy - unit.base_xy) > min_drive_m or abs(yaw - unit.base_yaw) > np.radians(5):
            unit.drive_to(xy, yaw)
        if not unit.execute_pose(cam_T, xy, yaw):  # simulator: collision detected and logged
            skipped["collision"] += 1
            continue
        pts, est_T = unit.capture(cam_T)
        captures.append((compact(pts), est_T))
        if on_capture is not None:  # viewer hook: (points in camera frame, estimated pose, base pose)
            on_capture(pts, est_T, xy, yaw, unit.agent.t)
    return captures, skipped


def scan_with_crane(crane, stations, travel_z, model, hmap, on_capture=None):
    """Visit the crane stations in order. Planner-side safety: the head box must clear the
    hangar structure and the sensed object (ClearanceMap); the simulator logs any contact."""
    cmap = ClearanceMap(model, hmap)
    captures, skipped = [], {"planner_unsafe": 0, "collision": 0}
    hx, hy, hz = 0.4, 0.3, 0.5
    for p in stations:
        probe = np.array([(p[0] + sx * hx, p[1] + sy * hy, p[2] + z) for sx in (-1, 0, 1)
                          for sy in (-1, 0, 1) for z in (0.0, hz)])
        if not cmap.ok_points(probe).all():
            skipped["planner_unsafe"] += 1
            continue
        if not crane.move_to(p, travel_z=travel_z(crane.pos, p)):
            skipped["collision"] += 1
            continue
        pts, est_T = crane.capture()
        captures.append((compact(pts), est_T))
        if on_capture is not None:
            on_capture(pts, est_T, p, crane.agent.t)
    return captures, skipped


def split_views(views, model):
    """Give each ground unit the views on its half of the object (by bearing from the centre),
    so the two units work on opposite sides at the same time."""
    c = (model.aabb_min + model.aabb_max) / 2
    ang = np.array([np.arctan2(T[1, 3] - c[1], T[0, 3] - c[0]) for T in views])
    a = [T for T, x in zip(views, ang) if -np.pi / 2 <= x < np.pi / 2]
    b = [T for T, x in zip(views, ang) if not (-np.pi / 2 <= x < np.pi / 2)]
    return a, b
