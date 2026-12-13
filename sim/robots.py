"""Ground unit: MiR600 AMR + Ewellix LIFTKIT lift column + Leica RTC360 laser scanner.

  * The AMR drives to a station; its TRUE pose differs from the commanded one by the
    per-station odometry noise in config/robots.yaml (from the GMR sample).
  * The lift column sets the scanner height (stroke 1.4 m at 80 mm/s), then the scanner
    runs one scan (RTC360, 6 mm @ 10 m, 2 min).
  * The pipeline gets back (points in scanner frame, ESTIMATED scanner pose). The estimate
    is odometry + lift encoder; it never sees the true pose. Registration to the hangar
    map then fixes it (pipeline/register_tls.py).
  * The MiR600's own D435 depth cameras are used while driving (floor patrol for small parts).
"""
import numpy as np

# Crop the pipeline asks the scanner sim for, per resolution setting (mm @ 10 m): past this
# range the points are more than ~7 mm apart (no 3 mm coverage) and noisier, so not kept.
KEEP_RANGE = {3: 24.0, 6: 12.0}
import trimesh
from scipy.spatial.transform import Rotation as R

from sim.clock import Agent, Battery, move_time
from sim.poses import look_at
from sim.truth.collision import CollisionChecker


def _d435_mount(y, yaw_deg, pitch_deg=25.0, x=0.68, z=0.30):
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    eye = np.array([x, y, z])
    return look_at(eye, eye + (np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)))


# MiR600 3D cameras: two RealSense D435 at the front corners, 0.30 m up, tilted 25 deg down
# and turned 20 deg outwards so their views overlap straight ahead (estimated mount; the MiR600 uses them to see low obstacles).
D435_MOUNTS = (_d435_mount(0.40, 20.0), _d435_mount(-0.40, -20.0))

SCANNER_HALF_H = 0.12          # RTC360 is 230 mm tall: optical centre ~0.12 m above its base


class GroundUnit:
    def __init__(self, name, world, robots_cfg, scanner_cfg_id="laser_scanner", log=None, seed=0):
        self.name, self.world, self.scanner = name, world, f"{name}_scanner"
        world.install_mobile(self.scanner, scanner_cfg_id)
        sc = world.sensor_cfgs[scanner_cfg_id]
        self.scan_time = sc["capture_time_s"]
        # RTC360 battery (rule 3): its own pair of GEB361s; at 15% the pair is hot-swapped for
        # the charged spare pair of the kit (60 s) and goes on the charger (charge_time_h).
        self.scanner_battery = Battery(sc["battery"]["runtime_h"], sc["battery"]["charge_time_h"])
        # resolution setting (mm @ 10 m) -> scan time (s), imaging off
        self.scan_times = {int(k): float(v) for k, v in sc.get("resolution_settings_s", {6: self.scan_time}).items()}
        amr, lift = robots_cfg["amr"], robots_cfg["lift_column"]
        self.deck_z = amr["height_m"]
        self.col_retracted = lift["retracted_height_m"]
        self.stroke = lift["stroke_m"]
        z0 = self.deck_z + self.col_retracted + SCANNER_HALF_H
        self.scanner_z_range = (z0, z0 + self.stroke)       # optical centre height above the floor
        self.speed = amr["scan_speed_mps"]
        self.accel = amr["accel_mps2"]
        self.turn_rate = np.radians(amr.get("turn_rate_dps", 30.0))
        self.lift_speed = lift["speed_mps"]
        n = amr["odometry_noise_per_station"]
        self.noise = (n["xy_mm"] / 1000, n["z_mm"] / 1000, n["yaw_deg"], n["roll_pitch_deg"])
        self.rng = np.random.default_rng(seed)
        self.agent = Agent(name, Battery(amr["battery_runtime_h"], amr["charge_time_h"]), log)
        self.track = []                # (t_start, t_end, xy_from, xy_to, yaw) of every drive (commanded poses)
        self.others = []               # the other ground units; their commanded tracks are shared by the fleet manager
        self.log = log
        hangar, obj = world.collision_meshes
        self.cc = CollisionChecker(hangar, obj)
        fx, fy = amr["footprint_m"]
        self.fx, self.fy = fx, fy
        self.base_mesh = trimesh.creation.box((fx, fy, self.deck_z))
        self.base_xy = np.array([0.0, 0.0])
        self.base_yaw = 0.0
        self.true_base = np.eye(4)
        self.lift_ext = 0.0
        self.scans = 0
        self.depths = [f"{name}_d435_left", f"{name}_d435_right"]
        for dname in self.depths:
            world.install_mobile(dname, "amr_depth_cam")
        self.depth_sigma = world._sensors[self.depths[0]].sigma

    @property
    def body_top(self):
        """Top of the unit (scanner head) at the current lift extension."""
        return self.scanner_z_range[0] + self.lift_ext + SCANNER_HALF_H

    # -- geometry helpers --------------------------------------------------------------------
    def _base_T(self, xy, yaw, z=None):
        T = np.eye(4)
        T[:3, :3] = R.from_euler("z", yaw).as_matrix()
        T[:3, 3] = (xy[0], xy[1], self.deck_z / 2 + 0.01 if z is None else z)  # 1 cm above floor
        return T

    def scanner_T(self, base_T, ext):
        """Scanner optical centre on top of the column (column at the AMR centre)."""
        T = base_T.copy()
        T[:3, 3] = base_T[:3, 3] + base_T[:3, :3] @ np.array([0.0, 0.0, self.scanner_z_range[0] + ext])
        return T

    def _column_parts(self, xy, yaw, ext):
        """Column and scanner boxes in world frame (for the simulator's collision check)."""
        h = self.col_retracted + ext
        col = trimesh.creation.box((0.30, 0.30, h))
        Tc = self._base_T(xy, yaw, z=self.deck_z + h / 2)
        head = trimesh.creation.box((0.24, 0.13, 0.25))
        Th = self._base_T(xy, yaw, z=self.scanner_z_range[0] + ext)
        return [(col, Tc), (head, Th)]

    def body_hits(self, xy, yaw, ext):
        hits = self.cc.check(self.name + "_base", self.base_mesh, self._base_T(xy, yaw))
        for k, (m, T) in enumerate(self._column_parts(xy, yaw, ext)):
            hits += self.cc.check(self.name + ("_column", "_scanner")[k], m, T)
        return hits

    # -- actions -----------------------------------------------------------------------------
    def drive_to(self, xy, yaw):
        dist = float(np.linalg.norm(np.asarray(xy) - self.base_xy))
        turn = abs((yaw - self.base_yaw + np.pi) % (2 * np.pi) - np.pi)
        if dist > 1e-3 or turn > 1e-3:
            t = move_time(dist, self.speed, self.accel) if dist > 1e-3 else 0.0
            t += turn / self.turn_rate                         # turn on the spot
            self.agent.spend(t, "drive", to=np.round(xy, 3).tolist())
            self.track.append((self.agent.t - t, self.agent.t, self.base_xy.copy(), np.asarray(xy, float), float(yaw)))
        sxy, sz, syaw, srp = self.noise
        err = np.eye(4)
        err[:3, :3] = R.from_euler("xyz", [self.rng.normal(0, np.radians(srp)), self.rng.normal(0, np.radians(srp)),
                                           self.rng.normal(0, np.radians(syaw))]).as_matrix()
        err[:3, 3] = (self.rng.normal(0, sxy), self.rng.normal(0, sxy), self.rng.normal(0, sz))
        self.base_xy, self.base_yaw = np.asarray(xy, float), yaw
        self.true_base = self._base_T(xy, yaw, z=0.0) @ err  # odometry error, unknown to the pipeline

    def patrol_move(self, xy, yaw):
        """Drive one patrol step. The simulator checks the AMR body at the new pose and
        stops (logs, returns False) on contact."""
        hits = self.body_hits(xy, yaw, 0.0)            # AMR + retracted column + scanner
        if hits:
            for h in hits:
                if self.log is not None:
                    self.log.event("collision", agent=self.name, t=round(self.agent.t, 3), **h)
            return False
        self.drive_to(xy, yaw)
        return True

    def give_way(self, xy, yaw, dwell_s=240.0, clearance=0.4, wait_s=5.0, max_wait_s=900.0):
        """Fleet manager: before a drive, wait until the other units' commanded tracks keep
        `clearance` m away from this drive and from its end pose for `dwell_s` (a scan
        and lift). Uses only commanded poses, which the fleet manager knows."""
        if not self.others:
            return
        a, b = self.base_xy.copy(), np.asarray(xy, float)
        dist = float(np.linalg.norm(b - a))
        turn = abs((yaw - self.base_yaw + np.pi) % (2 * np.pi) - np.pi)
        t_move = (move_time(dist, self.speed, self.accel) if dist > 1e-3 else 0.0) + turn / self.turn_rate
        waited = 0.0
        while waited <= max_wait_s:
            t0 = self.agent.t
            probes = [(t0 + f * t_move, a + f * (b - a), yaw) for f in np.linspace(0, 1, max(2, int(dist / 0.25) + 1))]
            probes += [(t0 + t_move + s, b, yaw) for s in np.arange(0.0, dwell_s + 1e-6, 2.0)]
            if not any(_overlap(p, y, *track_pose(o, t), self.fx, self.fy, clearance)
                       for o in self.others for t, p, y in probes):
                break
            self.agent.spend(wait_s, "wait", reason="give way to another unit")
            waited += wait_s

    def drive_segment(self, xy, yaw, step=0.25):
        """Turn to yaw, then drive straight to xy. The simulator checks the AMR body every
        `step` m along the way and stops there on contact (logged, returns False)."""
        self.give_way(xy, yaw)
        a, b = self.base_xy.copy(), np.asarray(xy, float)
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        for t in np.linspace(0, 1, n + 1)[1:]:
            p = a + t * (b - a)
            hits = self.body_hits(p, yaw, 0.0)
            if hits:
                for h in hits:
                    if self.log is not None:
                        self.log.event("collision", agent=self.name, t=round(self.agent.t, 3), **h)
                if t > 1.0 / n:
                    self.drive_to(a + (t - 1.0 / n) * (b - a), yaw)
                return False
        self.drive_to(b, yaw)
        return True

    def depth_capture(self):
        """One frame from each front D435 while driving (no extra time). Returns a list of
        (points in camera frame, estimated camera pose from odometry)."""
        est_base = self._base_T(self.base_xy, self.base_yaw, z=0.0)
        return [(self.world.capture_mobile(d, self.true_base @ M), est_base @ M)
                for d, M in zip(self.depths, D435_MOUNTS)]

    def set_lift(self, ext):
        ext = float(np.clip(ext, 0.0, self.stroke))
        d = abs(ext - self.lift_ext)
        if d > 1e-4:
            self.agent.spend(d / self.lift_speed, "lift", to=round(ext, 3))
        self.lift_ext = ext

    def scan(self, ext, roi=None, res=6):
        """Raise the column, check the unit at its true pose (simulator: detect + log, rule 17),
        then scan. Returns (points in scanner frame, estimated scanner pose) or None on a
        collision (the scan is skipped)."""
        self.set_lift(ext)
        hits = self.body_hits(self.true_base[:2, 3], self.base_yaw, self.lift_ext)
        for h in hits:
            if self.log is not None:
                self.log.event("collision", agent=self.name, t=round(self.agent.t, 3), **h)
        if hits:
            self.set_lift(0.0)
            return None
        true_T = self.scanner_T(self.true_base, self.lift_ext)
        est_T = self.scanner_T(self._base_T(self.base_xy, self.base_yaw, z=0.0), self.lift_ext)
        pts = self.world.capture_mobile(self.scanner, true_T, roi=roi, keep_range=KEEP_RANGE[res], resolution_mm=res)
        if self.scanner_battery.needs_charge:
            self.agent.spend(60.0, "battery_swap", device="RTC360")
            self.scanner_battery.level = 1.0
        self.agent.spend(self.scan_times[res], "scan", n=len(pts), res_mm=res)
        self.scanner_battery.drain(self.scan_times[res])
        self.scans += 1
        self.set_lift(0.0)                 # lower before driving (tip-over margin)
        return pts, est_T


def track_pose(u, t):
    """Commanded (xy, yaw) of ground unit u at time t, from its drive track."""
    p, yaw = (u.track[0][2], u.track[0][4]) if u.track else (u.base_xy, u.base_yaw)
    for t0, t1, a, b, y in u.track:
        if t < t0:
            break
        yaw = y
        p = b if t >= t1 else a + (t - t0) / max(t1 - t0, 1e-9) * (b - a)
    return np.asarray(p, float), yaw


def _overlap(p1, y1, p2, y2, fx, fy, margin=0.0):
    """Do two AMR footprints (fx x fy rectangles, grown by margin) overlap? Separating axes."""
    if np.linalg.norm(np.subtract(p1, p2)) > np.hypot(fx, fy) + 2 * margin:
        return False
    h = np.array([fx / 2 + margin, fy / 2 + margin])
    R1 = np.array([[np.cos(y1), -np.sin(y1)], [np.sin(y1), np.cos(y1)]])
    R2 = np.array([[np.cos(y2), -np.sin(y2)], [np.sin(y2), np.cos(y2)]])
    d = np.subtract(p2, p1)
    for ax in (R1[:, 0], R1[:, 1], R2[:, 0], R2[:, 1]):
        r1 = np.abs(R1.T @ ax) @ h
        r2 = np.abs(R2.T @ ax) @ h
        if abs(d @ ax) > r1 + r2:
            return False
    return True


def check_units_clear(units, log=None, step_s=0.5):
    """Simulator check (rule 17) for contact between ground units. The units are simulated
    one after the other, so their drives are replayed here on the shared clock and the two
    AMR footprints (rectangles at their poses) are compared every `step_s` seconds. The
    crane head works at z >= 17 m, far above the top of a raised column (about 2.7 m), so
    it cannot touch a ground unit. Returns the contacts (also written to the run log)."""
    hits = []
    for i in range(len(units)):
        for j in range(i + 1, len(units)):
            a, b = units[i], units[j]
            if not a.track or not b.track:
                continue
            inside = False
            for t in np.arange(0.0, max(a.agent.t, b.agent.t) + step_s, step_s):
                (pa, ya), (pb, yb) = track_pose(a, t), track_pose(b, t)
                close = _overlap(pa, ya, pb, yb, a.fx, a.fy)
                if close and not inside:
                    h = {"body": a.name + "_base", "with": b.name + "_base",
                         "point": np.round(np.r_[(pa + pb) / 2, 0.3], 3).tolist()}
                    hits.append(h)
                    if log is not None:
                        log.event("collision", agent=a.name, t=round(float(t), 3), **h)
                inside = close
    return hits
