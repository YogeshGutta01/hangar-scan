"""Crane sensor head: the hangar's existing overhead crane carries a fabricated head frame
with a Leica RTC360 laser scanner hung upside down under it (blind cone pointing up).

Motion model (config/robots.yaml, crane_head): bridge (x), trolley (y) and hoist (z) move at
the same time, each with a trapezoidal profile; then the head waits `settle_time_s` for sway.
Pose: the TRUE head pose differs from the commanded one by crane positioning error and
residual sway (estimated). The pipeline gets the commanded pose (crane encoders) back;
registration to the hangar map then fixes it (pipeline/register_tls.py).
"""
import numpy as np

from sim.robots import KEEP_RANGE
import trimesh
from scipy.spatial.transform import Rotation as R

from sim.clock import Agent, Battery, move_time
from sim.truth.collision import CollisionChecker

HEAD_SIZE = (0.6, 0.6, 0.7)      # fabricated head frame (m); scanner optical centre 0.12 m above its underside


def scanner_pose(xyz):
    """Scanner upside down at xyz: sensor z axis points down."""
    T = np.eye(4)
    T[:3, :3] = R.from_euler("x", np.pi).as_matrix()
    T[:3, 3] = xyz
    return T


class CraneHead:
    def __init__(self, world, robots_cfg, scanner_cfg_id="laser_scanner", log=None, seed=0,
                 start=(-12.0, 6.0, 17.0)):
        c = robots_cfg["crane_head"]
        self.world, self.scanner, self.log = world, "crane_scanner", log
        world.install_mobile(self.scanner, scanner_cfg_id)
        sc = world.sensor_cfgs[scanner_cfg_id]
        self.scan_time = sc["capture_time_s"]
        # RTC360 battery (rule 3): its own pair of GEB361s; at 15% the pair is hot-swapped for
        # the charged spare pair of the kit (60 s) and goes on the charger (charge_time_h).
        self.scanner_battery = Battery(sc["battery"]["runtime_h"], sc["battery"]["charge_time_h"])
        # resolution setting (mm @ 10 m) -> scan time (s), imaging off
        self.scan_times = {int(k): float(v) for k, v in sc.get("resolution_settings_s", {6: self.scan_time}).items()}
        self.v = np.array([c["bridge_speed_mps"], c["trolley_speed_mps"], c["hoist_speed_mps"]])
        self.accel = c["accel_mps2"]
        self.settle = c["settle_time_s"]
        self.max_z = c["keep_clear_z_m"] - HEAD_SIZE[2] - 0.2 + 0.12   # whole head stays below the band
        self.xy_lo = np.array(c["travel_x_m"][0:1] + c["travel_y_m"][0:1], float)
        self.xy_hi = np.array(c["travel_x_m"][1:2] + c["travel_y_m"][1:2], float)
        e = c["pose_error"]
        self.err = (e["xy_mm"] / 1000, e["z_mm"] / 1000, e["tilt_deg"], e["yaw_deg"])
        self.rng = np.random.default_rng(seed)
        self.agent = Agent("crane", None, log)
        self.pos = np.array(start, float)
        hangar, obj = world.collision_meshes
        self.cc = CollisionChecker(hangar, obj)
        self.head_mesh = trimesh.creation.box(HEAD_SIZE)
        self.scans = 0

    def head_T(self, xyz):
        T = np.eye(4)
        T[:3, 3] = np.asarray(xyz) + (0, 0, HEAD_SIZE[2] / 2 - 0.12)
        return T

    def can_reach(self, xyz):
        p = np.asarray(xyz)
        return bool(np.all(p[:2] >= self.xy_lo) and np.all(p[:2] <= self.xy_hi) and p[2] <= self.max_z)

    def move_to(self, xyz, travel_z=None):
        """Route: hoist up to `travel_z` (if higher), bridge + trolley together, lower.
        The simulator checks the head at the end pose; a collision is logged and the
        scan is skipped (returns False)."""
        xyz = np.asarray(xyz, float)
        tz = max(self.pos[2], xyz[2], travel_z if travel_z is not None else -np.inf)
        up = move_time(tz - self.pos[2], self.v[2], self.accel) if tz - self.pos[2] > 1e-4 else 0.0
        dxy = np.abs(xyz[:2] - self.pos[:2])
        across = max([move_time(float(dxy[i]), self.v[i], self.accel) for i in range(2) if dxy[i] > 1e-4] or [0.0])
        down = move_time(tz - xyz[2], self.v[2], self.accel) if tz - xyz[2] > 1e-4 else 0.0
        self.agent.spend(up + across + down + self.settle, "crane_move", to=np.round(xyz, 3).tolist())
        self.pos = xyz
        hits = self.cc.check("crane_head", self.head_mesh, self.head_T(xyz))
        for h in hits:
            if self.log is not None:
                self.log.event("collision", agent="crane", t=round(self.agent.t, 3), **h)
        return not hits

    def scan(self, roi=None, res=6):
        """Scan at the current position. Returns (points in scanner frame, estimated pose)."""
        cmd = scanner_pose(self.pos)
        sxy, sz, stilt, syaw = self.err
        E = R.from_euler("xyz", [self.rng.normal(0, np.radians(stilt)), self.rng.normal(0, np.radians(stilt)),
                                 self.rng.normal(0, np.radians(syaw))]).as_matrix()
        true = cmd.copy()
        true[:3, :3] = E @ cmd[:3, :3]
        true[:3, 3] += (self.rng.normal(0, sxy), self.rng.normal(0, sxy), self.rng.normal(0, sz))
        pts = self.world.capture_mobile(self.scanner, true, roi=roi, keep_range=KEEP_RANGE[res], resolution_mm=res)
        if self.scanner_battery.needs_charge:
            self.agent.spend(60.0, "battery_swap", device="RTC360")
            self.scanner_battery.level = 1.0
        self.agent.spend(self.scan_times[res], "scan", n=len(pts), res_mm=res)
        self.scanner_battery.drain(self.scan_times[res])
        self.scans += 1
        return pts, cmd
