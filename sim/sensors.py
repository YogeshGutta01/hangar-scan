"""Simulated perception sensors with datasheet FOV, range, resolution and noise.

Each capture returns points in the SENSOR frame, as a real sensor would.
Turning them into world points with an *estimated* pose is the pipeline's job.
"""
import numpy as np

from sim.poses import transform
from sim.truth.scene import TruthScene


def _incidence_ok(dirs, normals, max_deg):
    cos = np.abs(np.einsum("ij,ij->i", dirs, normals))
    return cos >= np.cos(np.radians(max_deg))


class AreaCamera:
    """Structured-light area camera (Zivid 2+ class).

    Noise model (from config):
      * per-point depth noise along the ray, sigma = sigma_at_focus * (d / focus)^2
      * per-capture scale (trueness) error, drawn N(0, trueness/2), clipped to +/- trueness
      * points past max incidence angle or outside the working range are dropped
    """

    def __init__(self, cfg: dict, subsample: int = 4, rng=None):
        self.cfg = cfg
        self.rng = rng or np.random.default_rng()
        w, h = cfg["resolution_px"]
        self.w, self.h = w // subsample, h // subsample
        fw, fh = cfg["fov_mm_at_focus"]
        f = cfg["focus_distance_m"] * 1000.0
        self.half_tan = (fw / 2 / f, fh / 2 / f)
        self.rmin, self.rmax = cfg["range_m"]
        u = np.linspace(-self.half_tan[0], self.half_tan[0], self.w)
        v = np.linspace(-self.half_tan[1], self.half_tan[1], self.h)
        uu, vv = np.meshgrid(u, v)
        d = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)], axis=1)
        self._dirs_sensor = d / np.linalg.norm(d, axis=1, keepdims=True)

    @property
    def capture_time_s(self):
        return self.cfg["capture_time_s"]

    def capture(self, scene: TruthScene, world_T_sensor: np.ndarray) -> np.ndarray:
        R, o = world_T_sensor[:3, :3], world_T_sensor[:3, 3]
        dirs_w = self._dirs_sensor @ R.T
        t, normals, _ = scene.raycast(np.repeat(o[None], len(dirs_w), 0), dirs_w)
        keep = np.isfinite(t) & (t >= self.rmin) & (t <= self.rmax)
        keep &= _incidence_ok(dirs_w, normals, self.cfg.get("max_incidence_deg", 70))
        t, d_s = t[keep], self._dirs_sensor[keep]
        n = self.cfg["noise"]
        focus = self.cfg["focus_distance_m"]
        sigma = n["sigma_at_focus_mm"] / 1000.0 * (t / focus) ** 2
        t = t + self.rng.normal(0.0, 1.0, len(t)) * sigma
        p = n.get("trueness_error_pct", 0.0) / 100.0
        scale = 1.0 + np.clip(self.rng.normal(0.0, p / 2), -p, p) if p else 1.0
        return (d_s * t[:, None]) * scale


class Lidar:
    """3D lidar (Livox Mid-360 class): non-repetitive pattern emulated by random
    directions inside the vertical FOV; range and angular noise from config."""

    def __init__(self, cfg: dict, points_per_frame: int | None = None, rng=None):
        self.cfg = cfg
        self.rng = rng or np.random.default_rng()
        self.n = points_per_frame or int(cfg["point_rate_hz"] / cfg["frame_rate_hz"])
        self.vmin, self.vmax = np.radians(cfg["vertical_fov_deg"])
        self.rmin, self.rmax = cfg["range_m"]

    def capture(self, scene: TruthScene, world_T_sensor: np.ndarray, frames: int = 1) -> np.ndarray:
        n = self.n * frames
        az = self.rng.uniform(0, 2 * np.pi, n)
        el = np.arcsin(self.rng.uniform(np.sin(self.vmin), np.sin(self.vmax), n))  # uniform on sphere band
        d_s = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
        R, o = world_T_sensor[:3, :3], world_T_sensor[:3, 3]
        t, _, _ = scene.raycast(np.repeat(o[None], n, 0), d_s @ R.T)
        keep = np.isfinite(t) & (t >= self.rmin) & (t <= self.rmax)
        t, d_s = t[keep], d_s[keep]
        t = t + self.rng.normal(0, self.cfg["range_noise_m_1sigma"], len(t))
        ang = np.radians(self.cfg["angular_noise_deg_1sigma"])
        d_s = d_s + self.rng.normal(0, ang, d_s.shape)
        d_s /= np.linalg.norm(d_s, axis=1, keepdims=True)
        return d_s * t[:, None]


class StereoDepth:
    """Active stereo depth camera (Intel RealSense D435 class).

    Pinhole grid over the datasheet FOV, subsampled 8x (160 x 90 rays) to keep patrols fast.
    Depth error grows with the square of distance (stereo): sigma(d) = e2 * 2 m * (d / 2 m)^2,
    where e2 is the RMS error at 2 m in config (2 %).
    """

    def __init__(self, cfg: dict, subsample: int = 8, rng=None):
        self.cfg = cfg
        self.rng = rng or np.random.default_rng()
        w, h = cfg["resolution_px"]
        fx, fy = np.radians(cfg["fov_deg"][0]) / 2, np.radians(cfg["fov_deg"][1]) / 2
        u = np.linspace(-np.tan(fx), np.tan(fx), w // subsample)
        v = np.linspace(-np.tan(fy), np.tan(fy), h // subsample)
        uu, vv = np.meshgrid(u, v)
        d = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)], axis=1)
        self._dirs_sensor = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.rmin, self.rmax = cfg["range_m"]
        self.e2 = cfg["noise"]["error_pct_at_2m"] / 100.0

    def sigma(self, d):
        return self.e2 * 2.0 * (np.asarray(d) / 2.0) ** 2

    def capture(self, scene: TruthScene, world_T_sensor: np.ndarray) -> np.ndarray:
        R, o = world_T_sensor[:3, :3], world_T_sensor[:3, 3]
        dirs_w = self._dirs_sensor @ R.T
        t, _, _ = scene.raycast(np.repeat(o[None], len(dirs_w), 0), dirs_w)
        keep = np.isfinite(t) & (t >= self.rmin) & (t <= self.rmax)
        t, d_s = t[keep], self._dirs_sensor[keep]
        t = t + self.rng.normal(0.0, 1.0, len(t)) * self.sigma(t)
        return d_s * t[:, None]


class TerrestrialScanner:
    """Terrestrial laser scanner (Leica RTC360 class), sensor frame: z up, x forward.

    Field of view 360 deg x 300 deg: the blind cone is the 60 deg (full angle) cone under the
    instrument. Resolution setting "6 mm @ 10 m" = 0.6 mrad between points.

    Rays simulated per scan (to keep a run on a laptop):
      * the whole dome at a coarse step (`dome_step_deg`), as the scanner would see walls,
        floor and catwalks (the pipeline registers on these), and
      * inside the region of interest the pipeline asks for (a world box around the object),
        every ray at the real 0.6 mrad step (found by a coarse pass, then refined).
    Noise: range noise per point from the datasheet (0.4 mm @ 10 m, 0.5 mm @ 20 m: linear),
    a per-scan range offset (range accuracy 1.0 mm + 10 ppm) and per-point angular noise
    (angular accuracy 18"). Returns past `max_incidence_deg` are dropped.
    """

    def __init__(self, cfg: dict, rng=None):
        self.cfg = cfg
        self.rng = rng or np.random.default_rng()
        self.rmin, self.rmax = cfg["range_m"]
        self.step = np.arctan(cfg["resolution_mm_at_10m"] / 1000.0 / 10.0)
        self.dome_step = np.radians(cfg.get("sim_dome_step_deg", 0.3))
        self.max_rays = int(cfg.get("sim_max_rays", 12_000_000))
        self.el_min = -np.radians(cfg["fov_deg"][1] / 2.0 - 90.0)     # 300 deg vertical: -60 deg
        n = cfg["noise"]
        self.rn10, self.rn20 = n["range_noise_mm_at_10m"] / 1000.0, n["range_noise_mm_at_20m"] / 1000.0
        self.ang = np.radians(n["angular_accuracy_arcsec"] / 3600.0)
        self.acc0, self.acc_ppm = n["range_accuracy_mm"] / 1000.0, n["range_accuracy_ppm"] * 1e-6
        # Realistic, not best case: datasheet noise is for a white (89 %) target at normal
        # incidence. Matte grey aircraft paint at oblique angles: x noise_factor, / sqrt(cos).
        self.noise_factor = n.get("realistic_factor", 2.0)

    @property
    def capture_time_s(self):
        return self.cfg["capture_time_s"]

    def range_sigma(self, d):
        slope = (self.rn20 - self.rn10) / 10.0
        return np.maximum(self.rn10 + slope * (np.asarray(d) - 10.0), 0.2e-3)

    @staticmethod
    def _dirs(az, el):
        ce = np.cos(el)
        return np.stack([ce * np.cos(az), ce * np.sin(az), np.sin(el)], axis=-1).reshape(-1, 3)

    def _grid(self, az0, az1, el0, el1, step):
        az = np.arange(az0, az1, step)
        el = np.arange(max(el0, self.el_min), min(el1, np.pi / 2), step)
        if len(az) == 0 or len(el) == 0:
            return np.zeros((0, 3))
        A, E = np.meshgrid(az, el)
        return self._dirs(A, E)

    def _roi_window(self, world_T_sensor, roi):
        lo, hi = np.asarray(roi[0], float), np.asarray(roi[1], float)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        inv = np.linalg.inv(world_T_sensor)
        c = corners @ inv[:3, :3].T + inv[:3, 3]
        if np.all((world_T_sensor[:3, 3] >= lo) & (world_T_sensor[:3, 3] <= hi)):
            return -np.pi, np.pi, self.el_min, np.pi / 2
        el = np.arctan2(c[:, 2], np.linalg.norm(c[:, :2], axis=1))
        a = np.sort(np.arctan2(c[:, 1], c[:, 0]))         # smallest arc holding all corner bearings
        gaps = np.diff(np.concatenate([a, a[:1] + 2 * np.pi]))
        k = int(np.argmax(gaps))
        az0 = a[(k + 1) % len(a)]
        return az0, az0 + 2 * np.pi - gaps[k], max(el.min(), self.el_min), min(el.max(), np.pi / 2)

    def _cast(self, scene, R, o, ds, offset):
        """Cast sensor-frame directions; returns (noisy points in sensor frame, true world hits)."""
        dw = ds @ R.T
        t, normals, _ = scene.raycast(np.repeat(o[None], len(dw), 0), dw)
        keep = np.isfinite(t) & (t >= self.rmin) & (t <= self.rmax)
        keep &= _incidence_ok(dw, normals, self.cfg.get("max_incidence_deg", 85))
        t, ds, dw, normals = t[keep], ds[keep], dw[keep], normals[keep]
        hit = o + dw * t[:, None]
        cos = np.clip(np.abs(np.einsum("ij,ij->i", dw, normals)), 0.2, 1.0)
        sig = self.range_sigma(t) * self.noise_factor / np.sqrt(cos)      # matte target, grazing angle
        t = t * (1 + self.rng.normal(0.0, 0.5 * self.acc_ppm)) + offset + self.rng.normal(0.0, 1.0, len(t)) * sig
        ds = ds + self.rng.normal(0.0, self.ang, ds.shape)
        ds /= np.linalg.norm(ds, axis=1, keepdims=True)
        return ds * t[:, None], hit

    def capture(self, scene: TruthScene, world_T_sensor: np.ndarray, roi=None, keep_range=None, resolution_mm=None) -> np.ndarray:
        """Whole dome at `dome_step` (walls, floor: used for registration) plus, inside the
        region of interest, every point at the real angular step. To keep this tractable the
        region is found with a pass at 8x the step, and only coarse cells whose returns land
        in the region (and within `keep_range`, a crop the pipeline asks for) are refined.
        The returned fine points are exactly what the scanner measures there."""
        R, o = world_T_sensor[:3, :3], world_T_sensor[:3, 3]
        step = np.arctan((resolution_mm or self.cfg["resolution_mm_at_10m"]) / 1000.0 / 10.0)
        offset = self.rng.normal(0.0, 0.5 * self.acc0)                 # per-scan range offset
        out = [self._cast(scene, R, o, self._grid(-np.pi, np.pi, self.el_min, np.pi / 2, self.dome_step), offset)[0]]
        if roi is None:
            return out[0]
        lo, hi = np.asarray(roi[0], float), np.asarray(roi[1], float)
        kr = keep_range or self.rmax
        az0, az1, el0, el1 = self._roi_window(world_T_sensor, roi)
        f = 8
        cs = step * f
        az = np.arange(az0, az1, cs)
        el = np.arange(el0, el1, cs)
        if len(az) == 0 or len(el) == 0:
            return out[0]
        A, E = np.meshgrid(az, el)
        dc = self._dirs(A, E)
        dw = dc @ R.T
        t, _, _ = scene.raycast(np.repeat(o[None], len(dw), 0), dw)
        hit = o + dw * np.where(np.isfinite(t), t, 0)[:, None]
        pad = cs * np.where(np.isfinite(t), t, 0) + 0.05
        m = np.isfinite(t) & (t <= kr + 1.0) & np.all((hit >= lo - pad[:, None]) & (hit <= hi + pad[:, None]), axis=1)
        m = m.reshape(A.shape)
        mm = m.copy()                                   # dilate one cell: edges of the object
        mm[1:] |= m[:-1]; mm[:-1] |= m[1:]; mm[:, 1:] |= m[:, :-1]; mm[:, :-1] |= m[:, 1:]
        ii, jj = np.nonzero(mm)
        sub = (np.arange(f) + 0.5) * step - cs / 2
        SA, SE = np.meshgrid(sub, sub)
        SA, SE = SA.ravel(), SE.ravel()
        cells_per_chunk = max(1, 3_000_000 // (f * f))
        for k in range(0, len(ii), cells_per_chunk):
            ci, cj = ii[k:k + cells_per_chunk], jj[k:k + cells_per_chunk]
            fa = (A[ci, cj][:, None] + SA[None]).ravel()
            fe = (E[ci, cj][:, None] + SE[None]).ravel()
            ok = (fe >= self.el_min) & (fe <= np.pi / 2)
            p, h = self._cast(scene, R, o, self._dirs(fa[ok], fe[ok]), offset)
            keep = np.all((h >= lo) & (h <= hi), axis=1) & (np.linalg.norm(h - o, axis=1) <= kr)
            out.append(p[keep].astype(np.float32))
        return np.vstack(out)


def make_sensor(cfg: dict, rng=None):
    kind = cfg["type"]
    if kind == "terrestrial_laser_scanner":
        return TerrestrialScanner(cfg, rng=rng)
    if kind == "structured_light":
        return AreaCamera(cfg, rng=rng)
    if kind == "stereo_depth":
        return StereoDepth(cfg, rng=rng)
    if kind.startswith("lidar") and kind != "lidar_2d":
        return Lidar(cfg, rng=rng)
    raise NotImplementedError(f"sensor type {kind} not simulated yet")


def to_world(points_sensor: np.ndarray, world_T_sensor: np.ndarray) -> np.ndarray:
    return transform(world_T_sensor, points_sensor)
