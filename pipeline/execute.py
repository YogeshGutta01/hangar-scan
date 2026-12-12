"""Run a list of camera views with one ground unit.

The PLANNER decides what is safe only from what it has sensed: the hangar map and the
coarse model (occupied AND unknown voxels count as obstacles). The simulator separately
checks every executed move against the truth and logs any collision.
"""
import numpy as np
from scipy.spatial import cKDTree

from pipeline.search import CoarseModel


class ClearanceMap:
    """Obstacles = occupied voxels + unknown voxels close to the detected object (where hidden
    parts of it could be). Unknown floor further out is lidar shadow; the AMR's own safety
    scanners and depth cameras cover that while it drives (modelled as clear in Step 4)."""

    def __init__(self, model: CoarseModel, hmap, clearance=0.3, unknown_margin=0.4):
        unk = model.centers(CoarseModel.UNKNOWN)
        near = np.all((unk > model.aabb_min - unknown_margin) & (unk < model.aabb_max + unknown_margin), axis=1)
        obst = np.vstack([model.centers(CoarseModel.OCCUPIED), unk[near]])
        self.tree = cKDTree(obst) if len(obst) else None
        self.hmap, self.clear = hmap, clearance
        self.half_voxel = model.voxel * 0.87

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
        if not cmap.ok_points(probe).all():
            skipped["planner_unsafe"] += 1
            continue
        if np.linalg.norm(xy - unit.base_xy) > min_drive_m or abs(yaw - unit.base_yaw) > np.radians(5):
            unit.drive_to(xy, yaw)
        if not unit.execute_pose(cam_T, xy, yaw):  # simulator: collision detected and logged
            skipped["collision"] += 1
            continue
        pts, est_T = unit.capture(cam_T)
        captures.append((pts, est_T))
        if on_capture is not None:  # viewer hook: (points in camera frame, estimated pose, base pose)
            on_capture(pts, est_T, xy, yaw, unit.agent.t)
    return captures, skipped
