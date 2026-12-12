"""Step 2 check: simulated sensors + collision logging.

    python scripts/step2_demo.py

1. Puts a 1 m test cube on the hangar floor, captures it with the Zivid 2+ M130 model
   from 1.0 m, saves runs/step2/cube.ply and reports the measured noise on the front face.
2. Scans the hangar with one Livox Mid-360 on the 12 m catwalk and counts hits on the cube.
3. Moves a box-shaped 'robot' into the north wall and shows the collision being logged.
"""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import trimesh
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim.clock import RunLog  # noqa: E402
from sim.io import write_ply  # noqa: E402
from sim.poses import look_at  # noqa: E402
from sim.sensors import AreaCamera, Lidar, to_world  # noqa: E402
from sim.truth.collision import CollisionChecker  # noqa: E402
from sim.truth.scene import TruthScene  # noqa: E402

out = ROOT / "runs" / "step2"
out.mkdir(parents=True, exist_ok=True)
sensors = {s["id"]: s for s in yaml.safe_load((ROOT / "config/sensors.yaml").read_text())["sensors"]}
rng = np.random.default_rng(0)

# --- 1. test cube --------------------------------------------------------------------------
cube = trimesh.creation.box(extents=(1, 1, 1))
cube.apply_translation((0, 0, 0.5))
tmp = Path(tempfile.mkdtemp()) / "cube.stl"
cube.export(tmp)
scene = TruthScene(ROOT / "assets/hangar.stl", tmp)

cam = AreaCamera(sensors["ground_arm_cam"], subsample=4, rng=rng)
eye = np.array([-1.5, 0.0, 0.5])  # 1.0 m in front of the cube's -x face
T = look_at(eye, (0.0, 0.0, 0.5))
t0 = time.perf_counter()
pts = to_world(cam.capture(scene, T), T)
print(f"[camera] {len(pts):,} points in {time.perf_counter() - t0:.2f} s "
      f"({cam.w}x{cam.h} rays, standoff 1.0 m)")
face = pts[np.abs(pts[:, 0] + 0.5) < 0.02]
print(f"[camera] front-face points: {len(face):,}; "
      f"x spread (noise + trueness) std = {1000 * face[:, 0].std():.3f} mm, "
      f"mean offset = {1000 * (face[:, 0].mean() + 0.5):+.3f} mm")
write_ply(pts, out / "cube.ply")
print(f"[camera] saved {out / 'cube.ply'}")

# --- 2. overview lidar ---------------------------------------------------------------------
lid = Lidar(sensors["overview_lidar"], rng=rng)
# Mid-360 vertical FOV is -7..+52 deg: mounted upright on a 12 m catwalk it cannot see the floor.
# Mount it upside down (rotate 180 deg about x) so it covers -52..+7 deg instead.
Tl = np.diag([1.0, -1.0, -1.0, 1.0])
Tl[:3, 3] = (0.0, -34.0, 12.4)  # middle of the south 12 m catwalk, 0.4 m above the deck
t0 = time.perf_counter()
lp = to_world(lid.capture(scene, Tl, frames=5), Tl)
on_cube = np.sum(np.linalg.norm(lp - (0, 0, 0.5), axis=1) < 0.9)
print(f"[lidar]  {len(lp):,} points from 5 frames in {time.perf_counter() - t0:.2f} s; "
      f"{on_cube} returns on the cube (~36 m away)")
write_ply(lp, out / "lidar_corner.ply")

# --- 3. collision logging ------------------------------------------------------------------
log = RunLog(out / "run_log.jsonl")
cc = CollisionChecker(scene.hangar, scene.object)
robot = trimesh.creation.box(extents=(1.35, 0.91, 1.5))  # MiR600 footprint, 1.5 m tall with arm
poses = []
for y in np.linspace(30.0, 36.5, 27):  # drive north toward the wall at y = 36 (inner face)
    P = np.eye(4)
    P[:3, 3] = (10.0, y, 0.76)
    poses.append(P)
ok, last, hits = cc.check_path("amr_1", robot, poses, log=log, t0=0.0, dt=0.25)
safe_y = poses[last][1, 3] if last >= 0 else None
print(f"[collide] path ok={ok}; stopped after pose {last} (y = {safe_y:.2f} m); first contact: {hits[:1]}")
print(f"[collide] logged to {out / 'run_log.jsonl'}")
