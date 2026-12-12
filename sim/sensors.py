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


def make_sensor(cfg: dict, rng=None):
    kind = cfg["type"]
    if kind == "structured_light":
        return AreaCamera(cfg, rng=rng)
    if kind == "stereo_depth":
        return StereoDepth(cfg, rng=rng)
    if kind.startswith("lidar") and kind != "lidar_2d":
        return Lidar(cfg, rng=rng)
    raise NotImplementedError(f"sensor type {kind} not simulated yet")


def to_world(points_sensor: np.ndarray, world_T_sensor: np.ndarray) -> np.ndarray:
    return transform(world_T_sensor, points_sensor)
