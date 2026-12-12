"""Crane sensor head: the hangar's existing overhead crane carries a sensor head with a
Zivid 2+ L110 looking straight down (and a Leica T-Mac on top, used in Step 7).

Motion model (config/robots.yaml, crane_head): bridge (x), trolley (y) and hoist (z) move at
the same time, each with a trapezoidal profile; then the head waits `settle_time_s` for sway.
Pose: the TRUE head pose differs from the commanded one by crane positioning error and
residual sway (estimated). The pipeline gets the commanded pose back; Step 7 replaces it
with the laser-tracker measurement.
"""
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R

from sim.clock import Agent, move_time
from sim.poses import look_at
from sim.truth.collision import CollisionChecker

HEAD_SIZE = (0.8, 0.6, 0.5)      # fabricated sensor head frame (m), camera at its underside


def down_pose(xyz):
    """Camera pose at xyz looking straight down (+x of the image along world +x)."""
    return look_at(xyz, np.asarray(xyz, float) - (0, 0, 1.0), up=(1.0, 0, 0))


class CraneHead:
    def __init__(self, world, robots_cfg, cam_cfg_id="crane_head_cam", log=None, seed=0,
                 start=(12.0, 6.0, 17.0)):
        c = robots_cfg["crane_head"]
        self.world, self.cam, self.log = world, "crane_cam", log
        world.install_mobile(self.cam, cam_cfg_id)
        self.capture_time = world.sensor_cfgs[cam_cfg_id]["capture_time_s"]
        self.v = np.array([c["bridge_speed_mps"], c["trolley_speed_mps"], c["hoist_speed_mps"]])
        self.accel = c["accel_mps2"]
        self.settle = c["settle_time_s"]
        self.max_cam_z = c["keep_clear_z_m"] - HEAD_SIZE[2] - 0.2   # whole head stays below the band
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
        self.captures = 0
        from sim.world import hand_eye
        self.he_true, self.he_cal = hand_eye(self.rng)
        self.pose_sources = {"tracker": 0, "odometry": 0}

    def head_T(self, cam_xyz):
        T = np.eye(4)
        T[:3, 3] = np.asarray(cam_xyz) + (0, 0, HEAD_SIZE[2] / 2)
        return T

    def can_reach(self, cam_xyz):
        p = np.asarray(cam_xyz)
        return bool(np.all(p[:2] >= self.xy_lo) and np.all(p[:2] <= self.xy_hi) and p[2] <= self.max_cam_z)

    def move_to(self, cam_xyz, travel_z=None):
        """Route: hoist up to `travel_z` (if higher), bridge + trolley together, lower.
        The simulator checks the head at the end pose; a collision is logged and the
        capture is skipped (returns False)."""
        cam_xyz = np.asarray(cam_xyz, float)
        tz = max(self.pos[2], cam_xyz[2], travel_z if travel_z is not None else -np.inf)
        up = move_time(tz - self.pos[2], self.v[2], self.accel) if tz - self.pos[2] > 1e-4 else 0.0
        dxy = np.abs(cam_xyz[:2] - self.pos[:2])
        across = max([move_time(float(dxy[i]), self.v[i], self.accel) for i in range(2) if dxy[i] > 1e-4] or [0.0])
        down = move_time(tz - cam_xyz[2], self.v[2], self.accel) if tz - cam_xyz[2] > 1e-4 else 0.0
        self.agent.spend(up + across + down + self.settle, "crane_move", to=np.round(cam_xyz, 3).tolist())
        self.pos = cam_xyz
        hits = self.cc.check("crane_head", self.head_mesh, self.head_T(cam_xyz))
        for h in hits:
            if self.log is not None:
                self.log.event("collision", agent="crane", t=round(self.agent.t, 3), **h)
        return not hits

    def capture(self):
        """Capture at the current position. Returns (points in camera frame, estimated pose,
        pose source): the tracker's T-Mac measurement if a tracker sees it, else encoders."""
        cmd = down_pose(self.pos)
        sxy, sz, stilt, syaw = self.err
        E = np.eye(4)
        E[:3, :3] = R.from_euler("xyz", [self.rng.normal(0, np.radians(stilt)), self.rng.normal(0, np.radians(stilt)),
                                         self.rng.normal(0, np.radians(syaw))]).as_matrix()
        E[:3, 3] = (self.rng.normal(0, sxy), self.rng.normal(0, sxy), self.rng.normal(0, sz))
        true = cmd.copy()
        true[:3, :3] = E[:3, :3] @ cmd[:3, :3]
        true[:3, 3] += E[:3, 3]
        pts = self.world.capture_mobile(self.cam, true)
        self.agent.spend(self.capture_time, "capture", agent_cam=self.cam, n=len(pts))
        self.captures += 1
        est, ti = self.world.tracked_pose(true, self.he_true, self.he_cal)
        if est is None:
            self.pose_sources["odometry"] += 1
            return pts, cmd, "odometry"
        self.pose_sources["tracker"] += 1
        return pts, est, f"tracker_{ti}"
