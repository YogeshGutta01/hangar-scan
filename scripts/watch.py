"""Watch a scan in a 3D window (Open3D). Step 8 replaces this with the web viewer.

    python scripts/watch.py                   # cavity box test object
    python scripts/watch.py pipe 4            # any test object + seed
    python scripts/watch.py tilted_plate 12 wall   # same object + seed, placed near a wall (as in the batch)
    python scripts/watch.py path/to/obj.stl   # your own STL

What you see:
  grey         the hangar STL as a cutaway (roof, south and west walls hidden) + 10 m floor grid
  red points   what the 4 overview lidars found (search, first 10 s)
  orange box   the ground unit (MiR600 + lift + arm), moving station to station
  blue pyramid the Zivid camera and its field of view at each capture
  coloured     the stitched point cloud growing capture by capture (colour = height)

Mouse: left-drag rotate, scroll zoom, shift+drag pan. Close the window to finish.
Tip: record it with Cmd+Shift+5 -> "Record Selected Portion".
"""
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.test_objects import OBJECTS, make  # noqa: E402
from pipeline.execute import scan_with_ground_unit  # noqa: E402
from pipeline.map import HangarMap  # noqa: E402
from pipeline.plan_basic import shell_views  # noqa: E402
from pipeline.search import find_object, overview_lidar_poses  # noqa: E402
from scripts.viz_hangar import hangar_cutaway  # noqa: E402
from sim.poses import transform  # noqa: E402
from sim.robots import GroundUnit  # noqa: E402
from sim.world import World  # noqa: E402

DELAY_S = 0.05  # pause per capture; raise it to slow the replay down

arg = sys.argv[1] if len(sys.argv) > 1 else "cavity_box"
if arg in OBJECTS:
    stl = make(arg, ROOT / "runs" / "watch", seed=int(sys.argv[2]) if len(sys.argv) > 2 else 2,
               near_wall="wall" in sys.argv[3:])
else:
    stl = Path(arg)

cfgs = {s["id"]: s for s in yaml.safe_load((ROOT / "config/sensors.yaml").read_text())["sensors"]}
robots = yaml.safe_load((ROOT / "config/robots.yaml").read_text())["robots"]
world = World(ROOT / "assets/hangar.stl", stl, cfgs, seed=2)
for n, T in overview_lidar_poses().items():
    world.install_fixed(n, "overview_lidar", T)
unit = GroundUnit("ground_1", world, robots, seed=3)
hmap = HangarMap(ROOT / "assets/hangar.stl")

print("searching with the overview lidars ...")
model, _ = find_object(world, hmap)
if model is None:
    sys.exit("object too small for the lidars (floor patrol comes in Step 6)")

vis = o3d.visualization.Visualizer()
vis.create_window("Hangar scan - live", width=1400, height=900)
opt = vis.get_render_option()
opt.background_color = np.array([0.08, 0.09, 0.11])
opt.point_size = 2.0

# hangar: floor outline + a 10 m grid, cheap to draw
lines, pts = [], []
for x in np.arange(-40, 41, 10):
    pts += [(x, -36, 0), (x, 36, 0)]
for y in np.arange(-36, 37, 9):
    pts += [(-40, y, 0), (40, y, 0)]
lines = [(i, i + 1) for i in range(0, len(pts), 2)]
grid = o3d.geometry.LineSet(o3d.utility.Vector3dVector(pts), o3d.utility.Vector2iVector(lines))
grid.paint_uniform_color((0.35, 0.37, 0.4))
vis.add_geometry(grid)
opt.mesh_show_back_face = True
vis.add_geometry(hangar_cutaway())  # the real hangar STL: catwalks, crane runways, crane

found = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(model.points))
found.paint_uniform_color((1.0, 0.25, 0.2))
vis.add_geometry(found)

robot = o3d.geometry.TriangleMesh.create_box(1.35, 0.91, 1.32)
robot.translate((-0.675, -0.455, 0.0))
robot.compute_vertex_normals()
robot.paint_uniform_color((1.0, 0.6, 0.1))
robot_pose = np.eye(4)
vis.add_geometry(robot)

frustum = o3d.geometry.LineSet()
vis.add_geometry(frustum)
cloud = o3d.geometry.PointCloud()
vis.add_geometry(cloud)

ctr = vis.get_view_control()
center = (model.aabb_min + model.aabb_max) / 2
ctr.set_lookat(center)
ctr.set_front((-0.6, -0.6, 0.55))
ctr.set_up((0, 0, 1))
ctr.set_zoom(0.25)

acc = []
cam_cfg = cfgs["ground_arm_cam"]
hw = cam_cfg["fov_mm_at_focus"][0] / 2 / 1000 / cam_cfg["focus_distance_m"]
hh = cam_cfg["fov_mm_at_focus"][1] / 2 / 1000 / cam_cfg["focus_distance_m"]


def frustum_lines(T, depth=1.0):
    c = np.array([[0, 0, 0], [-hw, -hh, 1], [hw, -hh, 1], [hw, hh, 1], [-hw, hh, 1]]) * [depth, depth, depth]
    p = transform(T, c)
    ls = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
    return p, ls


def on_capture(p_cam, est_T, xy, yaw, t):
    global robot_pose
    w = transform(est_T, p_cam)[::20]  # thin for display only
    if len(w):
        w = w[hmap.distance_to_structure(w) > 0.05]  # hide floor
    acc.append(w)
    allp = np.vstack(acc)
    if len(allp):
        cloud.points = o3d.utility.Vector3dVector(allp)
        z = (allp[:, 2] - allp[:, 2].min()) / (np.ptp(allp[:, 2]) + 1e-9)
        cloud.colors = o3d.utility.Vector3dVector(np.stack([0.2 + 0.6 * z, 0.8 - 0.3 * z, 1.0 - 0.7 * z], 1))
    T = np.eye(4)
    T[:3, :3] = o3d.geometry.get_rotation_matrix_from_xyz((0, 0, yaw))
    T[:3, 3] = (xy[0], xy[1], 0)
    robot.transform(T @ np.linalg.inv(robot_pose))
    robot_pose = T
    fp, fl = frustum_lines(est_T)
    frustum.points = o3d.utility.Vector3dVector(fp)
    frustum.lines = o3d.utility.Vector2iVector(fl)
    frustum.paint_uniform_color((0.3, 0.6, 1.0))
    for g in (cloud, robot, frustum):
        vis.update_geometry(g)
    vis.poll_events()
    vis.update_renderer()
    print(f"\rsim time {t / 60:5.1f} min | captures {len(acc):4d} | points shown {len(allp):,}", end="")
    time.sleep(DELAY_S)


views = shell_views(model)
scan_with_ground_unit(unit, views, model, hmap, on_capture=on_capture)
print("\nscan finished - close the window to exit")
while vis.poll_events():
    vis.update_renderer()
    time.sleep(0.02)
vis.destroy_window()
