"""Ground unit: MiR600 AMR + lift column + FANUC CRX-20iA/L arm + Zivid 2+ M130.

Step 4 model (simplified, honest about it):
  * The AMR drives to a station; its TRUE pose differs from the commanded one by the
    per-station odometry noise in config/robots.yaml (from the GMR sample).
  * The arm places the camera anywhere within its 1.418 m reach of the shoulder; the lift
    column sets the shoulder height. Joint-level kinematics come in Step 6; here the
    camera body and the AMR+arm envelope are collision-checked at every pose.
  * The pipeline gets back (points in camera frame, ESTIMATED camera pose). The estimate is
    the commanded pose, i.e. odometry only; it never sees the true pose.
"""
import numpy as np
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


class GroundUnit:
    def __init__(self, name, world, robots_cfg, cam_cfg_id="ground_arm_cam", log=None, seed=0):
        self.name, self.world, self.cam = name, world, f"{name}_cam"
        world.install_mobile(self.cam, cam_cfg_id)
        self.capture_time = world.sensor_cfgs[cam_cfg_id]["capture_time_s"]
        amr, arm, lift = robots_cfg["amr"], robots_cfg["arm"], robots_cfg["lift_column"]
        self.reach = arm["reach_m"]
        self.deck_z = amr["height_m"]
        self.shoulder_z_range = (self.deck_z + 0.25, self.deck_z + 0.25 + lift["stroke_m"])
        self.speed = amr["scan_speed_mps"]
        self.accel = amr["accel_mps2"]
        self.turn_rate = np.radians(amr.get("turn_rate_dps", 30.0))
        self.lift_speed = lift["speed_mps"]
        self.tcp_speed = arm["tcp_speed_mps"]
        n = amr["odometry_noise_per_station"]
        self.noise = (n["xy_mm"] / 1000, n["z_mm"] / 1000, n["yaw_deg"], n["roll_pitch_deg"])
        self.rng = np.random.default_rng(seed)
        self.agent = Agent(name, Battery(amr["battery_runtime_h"], amr["charge_time_h"]), log)
        self.log = log
        hangar, obj = world.collision_meshes
        self.cc = CollisionChecker(hangar, obj)
        fx, fy = amr["footprint_m"]
        self.base_mesh = trimesh.creation.box((fx, fy, self.deck_z + 1.0))  # AMR + lift + folded arm
        self.cam_mesh = trimesh.creation.box((0.17, 0.12, 0.06))              # Zivid 2+ body
        self.base_xy = np.array([0.0, 0.0])
        self.base_yaw = 0.0
        self.true_base = np.eye(4)
        self.cam_xyz = None
        self.captures = 0
        from sim.world import hand_eye
        self.he_true, self.he_cal = hand_eye(self.rng)
        self.pose_sources = {"tracker": 0, "odometry": 0}
        self.depths = [f"{name}_d435_left", f"{name}_d435_right"]
        for dname in self.depths:
            world.install_mobile(dname, "amr_depth_cam")
        self.depth_sigma = world._sensors[self.depths[0]].sigma

    # -- geometry helpers --------------------------------------------------------------------
    def _base_T(self, xy, yaw, z=None):
        T = np.eye(4)
        T[:3, :3] = R.from_euler("z", yaw).as_matrix()
        T[:3, 3] = (xy[0], xy[1], (self.deck_z + 1.0) / 2 + 0.01 if z is None else z)  # 1 cm above floor
        return T

    def base_for(self, cam_T):
        """Where to park so the camera pose is reachable: behind the camera, facing it.
        0.9 m back for low views; closer for high views, so the arm can still reach up."""
        fwd = cam_T[:3, 2].copy()
        fwd[2] = 0
        fwd = fwd / (np.linalg.norm(fwd) + 1e-9) if np.linalg.norm(fwd) > 1e-3 else np.array([1.0, 0, 0])
        dz = max(0.0, cam_T[2, 3] - self.shoulder_z_range[1])
        back = min(0.9, np.sqrt(max((0.95 * self.reach) ** 2 - dz ** 2, 0.0)))
        xy = cam_T[:2, 3] - back * fwd[:2]
        return xy, float(np.arctan2(fwd[1], fwd[0]))

    def reachable(self, cam_T, base_xy):
        shoulder_z = np.clip(cam_T[2, 3], *self.shoulder_z_range)
        shoulder = np.array([base_xy[0], base_xy[1], shoulder_z])
        return np.linalg.norm(cam_T[:3, 3] - shoulder) <= self.reach

    def collisions(self, cam_T, base_xy, yaw):
        """SIMULATOR-side truth check of an executed pose (detect + log, rule 17).
        The planner must never use this to choose views."""
        hits = self.cc.check(self.name + "_base", self.base_mesh, self._base_T(base_xy, yaw))
        hits += self.cc.check(self.name + "_cam", self.cam_mesh, cam_T)
        return hits

    # -- actions -----------------------------------------------------------------------------
    def drive_to(self, xy, yaw):
        dist = float(np.linalg.norm(np.asarray(xy) - self.base_xy))
        turn = abs((yaw - self.base_yaw + np.pi) % (2 * np.pi) - np.pi)
        if dist > 1e-3 or turn > 1e-3:
            t = move_time(dist, self.speed, self.accel) if dist > 1e-3 else 0.0
            t += turn / self.turn_rate                         # turn on the spot
            self.agent.spend(t, "drive", to=np.round(xy, 3).tolist())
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
        hits = self.cc.check(self.name + "_base", self.base_mesh, self._base_T(xy, yaw))
        if hits:
            for h in hits:
                if self.log is not None:
                    self.log.event("collision", agent=self.name, t=round(self.agent.t, 3), **h)
            return False
        self.drive_to(xy, yaw)
        return True

    def depth_capture(self):
        """One frame from each front D435 while driving (no extra time). Returns a list of
        (points in camera frame, estimated camera pose from odometry)."""
        est_base = self._base_T(self.base_xy, self.base_yaw, z=0.0)
        return [(self.world.capture_mobile(d, self.true_base @ M), est_base @ M)
                for d, M in zip(self.depths, D435_MOUNTS)]

    def execute_pose(self, cam_T, xy, yaw):
        """Simulator executes the move; returns False (and logs) if it collides."""
        hits = self.collisions(cam_T, xy, yaw)
        for h in hits:
            if self.log is not None:
                self.log.event("collision", agent=self.name, t=round(self.agent.t, 3), **h)
        return not hits

    def capture(self, cam_T_cmd):
        """Move the arm to the commanded camera pose (relative to the base) and capture.
        Returns (points in camera frame, estimated world pose of the camera, pose source):
        the laser tracker's T-Mac measurement when a tracker sees it, else odometry."""
        d = 0.0 if self.cam_xyz is None else float(np.linalg.norm(cam_T_cmd[:3, 3] - self.cam_xyz))
        self.agent.spend(d / self.tcp_speed + 1.0, "arm_move")
        self.cam_xyz = cam_T_cmd[:3, 3].copy()
        est_base = self._base_T(self.base_xy, self.base_yaw, z=0.0)
        base_T_cam = np.linalg.inv(est_base) @ cam_T_cmd          # what the arm executes
        true_cam = self.true_base @ base_T_cam                     # where the camera really is
        pts = self.world.capture_mobile(self.cam, true_cam)
        self.agent.spend(self.capture_time, "capture", n=len(pts))
        self.captures += 1
        est, ti = self.world.tracked_pose(true_cam, self.he_true, self.he_cal)
        if est is None:                      # no tracker sees the T-Mac: odometry + arm
            self.pose_sources["odometry"] += 1
            return pts, cam_T_cmd, "odometry"
        self.pose_sources["tracker"] += 1
        return pts, est, f"tracker_{ti}"
