"""Leica AT960 laser trackers measuring a Leica T-Mac on each moving camera (6-DoF).

Simulator side (needs the truth scene for line of sight). A measurement succeeds when the
T-Mac is 2-30 m from the tracker and the laser line is not blocked by the hangar or the
object (the T-Mac's +/-45 deg working angle is met by turning it, see measure()). Noise from config:
position MPE 15 um + 6 um/m (MPE taken as 2 sigma), orientation 0.01 deg (1 sigma).

The trackers' own poses in the hangar frame come from referencing a set of fixed reflector
nests on the hangar walls after each tracker is set down (standard practice); that leaves a
small fixed error per tracker per run, drawn once here.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

TRACKER_HEAD_Z = 1.6        # tracker head height on its stand (m)


class TrackerNetwork:
    def __init__(self, scene, cfg, rng, ref_pos_sigma_m=0.0001, ref_ang_sigma_deg=0.001):
        self.scene, self.cfg, self.rng = scene, cfg, rng
        self.rmin, self.rmax = cfg["range_m"]
        mpe = cfg["position_mpe_um"]
        self.mpe = (mpe["fixed"] * 1e-6, mpe["per_m"] * 1e-6)
        self.ang = np.radians(cfg["angle_error_deg_1sigma"])
        self.half_angle = np.radians(cfg["vertical_fov_deg"][1])
        self.ref = (ref_pos_sigma_m, np.radians(ref_ang_sigma_deg))
        self.heads = []            # true head positions
        self.ref_err = []          # fixed referencing error per tracker (rotation, translation)

    def install(self, xy):
        self.heads.append(np.array([xy[0], xy[1], TRACKER_HEAD_Z]))
        self.ref_err.append((R.from_rotvec(self.rng.normal(0, self.ref[1], 3)).as_matrix(),
                             self.rng.normal(0, self.ref[0], 3)))

    def visible(self, i, p, tmac_axis):
        h = self.heads[i]
        d = p - h
        r = float(np.linalg.norm(d))
        if not (self.rmin <= r <= self.rmax):
            return False, r
        u = d / r
        if tmac_axis is not None and np.dot(-u, tmac_axis) < np.cos(self.half_angle):
            return False, r                                     # T-Mac must face the tracker
        t, _, _ = self.scene.raycast(h[None], u[None])
        return bool(t[0] >= r - 0.05), r                        # nothing in between

    def measure(self, true_T_tmac, tmac_axis_local=None):
        """Best visible tracker's measurement of the T-Mac pose, or (None, None).
        tmac_axis_local=None: the carrier turns the T-Mac towards the tracker (arm J6 roll
        about the optical axis, or the crane head's rotary stage), so only range and line of
        sight limit the measurement."""
        p = true_T_tmac[:3, 3]
        axis = None if tmac_axis_local is None else true_T_tmac[:3, :3] @ np.asarray(tmac_axis_local)
        best = None
        for i in range(len(self.heads)):
            ok, r = self.visible(i, p, axis)
            if ok and (best is None or r < best[1]):
                best = (i, r)
        if best is None:
            return None, None
        i, r = best
        sigma = (self.mpe[0] + self.mpe[1] * r) / 2.0
        M = true_T_tmac.copy()
        M[:3, 3] = p + self.rng.normal(0, sigma, 3)
        M[:3, :3] = R.from_rotvec(self.rng.normal(0, self.ang, 3)).as_matrix() @ M[:3, :3]
        Rr, tr = self.ref_err[i]                                # tracker-to-hangar referencing error
        M[:3, :3] = Rr @ M[:3, :3]
        M[:3, 3] = Rr @ (M[:3, 3] - self.heads[i]) + self.heads[i] + tr
        return M, i
