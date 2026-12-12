"""Watch a full scan in a 3D window (Open3D). Step 8 replaces this with the web viewer.

    python scripts/watch.py                        # cavity box test object
    python scripts/watch.py pipe 4                 # any test object + seed
    python scripts/watch.py tilted_plate 12 wall   # same object + seed, placed near a wall (as in the batch)
    python scripts/watch.py bracket 0              # small part: watch the floor patrol find it
    python scripts/watch.py path/to/obj.stl        # your own STL

What you see:
  grey          the hangar STL as a cutaway (roof, south and west walls hidden) + 10 m floor grid
  red points    what the search found (overview lidars, or the floor patrol for small parts)
  orange boxes  ground unit 1 and 2 (MiR600 + lift + arm); during a patrol they drive lanes
  yellow dots   floor-patrol hits (D435 points standing up from the floor)
  blue box      the crane sensor head, when the object is too tall for the arms to see its top
  pyramid       the camera that just captured (green = ground units, blue = crane)
  coloured      the stitched point cloud growing capture by capture (colour = height)

It runs the real pipeline (run.py) and replays it as it goes. Units run one after the other
on screen; in simulated time they work in parallel.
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
from pipeline.map import HangarMap  # noqa: E402
from run import run  # noqa: E402
from scripts.viz_hangar import hangar_cutaway  # noqa: E402
from sim.poses import transform  # noqa: E402

DELAY_S = 0.05        # pause per capture; raise it to slow the replay down
PATROL_EVERY = 4      # redraw every n-th patrol step (patrols have hundreds of steps)

arg = sys.argv[1] if len(sys.argv) > 1 else "cavity_box"
seed = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 2
if arg in OBJECTS:
    stl = make(arg, ROOT / "runs" / "watch", seed=seed, near_wall="wall" in sys.argv[3:])
else:
    stl = Path(arg)

cfgs = {s["id"]: s for s in yaml.safe_load((ROOT / "config/sensors.yaml").read_text())["sensors"]}
hmap = HangarMap(ROOT / "assets/hangar.stl")

vis = o3d.visualization.Visualizer()
vis.create_window("Hangar scan - live", width=1400, height=900)
opt = vis.get_render_option()
opt.background_color = np.array([0.08, 0.09, 0.11])
opt.point_size = 2.0
opt.mesh_show_back_face = True

pts = []
for x in np.arange(-40, 41, 10):
    pts += [(x, -36, 0), (x, 36, 0)]
for y in np.arange(-36, 37, 9):
    pts += [(-40, y, 0), (40, y, 0)]
grid = o3d.geometry.LineSet(o3d.utility.Vector3dVector(pts),
                            o3d.utility.Vector2iVector([(i, i + 1) for i in range(0, len(pts), 2)]))
grid.paint_uniform_color((0.35, 0.37, 0.4))
vis.add_geometry(grid)
vis.add_geometry(hangar_cutaway())


def box(size, color, center_bottom=True):
    m = o3d.geometry.TriangleMesh.create_box(*size)
    m.translate((-size[0] / 2, -size[1] / 2, 0.0 if center_bottom else -size[2] / 2))
    m.compute_vertex_normals()
    m.paint_uniform_color(color)
    return m


robots = {n: box((1.35, 0.91, 1.32), (1.0, 0.6, 0.1)) for n in ("ground_1", "ground_2")}
poses = {n: np.eye(4) for n in robots}
crane = box((0.8, 0.6, 0.5), (0.25, 0.45, 0.95))
poses["crane"] = np.eye(4)
for g in list(robots.values()):
    vis.add_geometry(g)
found = o3d.geometry.PointCloud()
patrol_hits = o3d.geometry.PointCloud()
frustum = o3d.geometry.LineSet()
cloud = o3d.geometry.PointCloud()
for g in (found, patrol_hits, frustum, cloud):
    vis.add_geometry(g)
ctr = vis.get_view_control()
ctr.set_lookat((0, 0, 0))
ctr.set_front((-0.6, -0.6, 0.55))
ctr.set_up((0, 0, 1))
ctr.set_zoom(0.6)

acc, hits_acc, state = [], [], {"crane_shown": False, "step": 0}


def place(name, geom, xyz, yaw=0.0):
    T = np.eye(4)
    T[:3, :3] = o3d.geometry.get_rotation_matrix_from_xyz((0, 0, yaw))
    T[:3, 3] = xyz
    geom.transform(T @ np.linalg.inv(poses[name]))
    poses[name] = T
    vis.update_geometry(geom)


def show_frustum(T, cfg_id, color):
    c = cfgs[cfg_id]
    hw = c["fov_mm_at_focus"][0] / 2000 / c["focus_distance_m"]
    hh = c["fov_mm_at_focus"][1] / 2000 / c["focus_distance_m"]
    d = c["focus_distance_m"]
    p = transform(T, np.array([[0, 0, 0], [-hw, -hh, 1], [hw, -hh, 1], [hw, hh, 1], [-hw, hh, 1]]) * d)
    frustum.points = o3d.utility.Vector3dVector(p)
    frustum.lines = o3d.utility.Vector2iVector([(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)])
    frustum.paint_uniform_color(color)
    vis.update_geometry(frustum)


def add_points(p_cam, est_T):
    w = transform(est_T, p_cam)[::20]
    if len(w):
        w = w[hmap.distance_to_structure(w) > 0.05]
    acc.append(w)
    allp = np.vstack(acc)
    if len(allp):
        cloud.points = o3d.utility.Vector3dVector(allp)
        z = (allp[:, 2] - allp[:, 2].min()) / (np.ptp(allp[:, 2]) + 1e-9)
        cloud.colors = o3d.utility.Vector3dVector(np.stack([0.2 + 0.6 * z, 0.8 - 0.3 * z, 1.0 - 0.7 * z], 1))
        vis.update_geometry(cloud)
    return len(allp)


def refresh(msg):
    vis.poll_events()
    vis.update_renderer()
    print("\r" + msg, end="")


def on_patrol(i, xy, yaw, t, new):
    if len(new):
        hits_acc.append(new)
        patrol_hits.points = o3d.utility.Vector3dVector(np.vstack(hits_acc))
        patrol_hits.paint_uniform_color((1.0, 0.9, 0.2))
        vis.update_geometry(patrol_hits)
    state["step"] += 1
    name = f"ground_{i + 1}"
    place(name, robots[name], (xy[0], xy[1], 0.0), yaw)
    if state["step"] % PATROL_EVERY == 0:
        refresh(f"floor patrol | sim time {t / 60:5.1f} min | depth frames {state['step']:5d}")


def on_found(model):
    found.points = o3d.utility.Vector3dVector(model.points)
    found.paint_uniform_color((1.0, 0.25, 0.2))
    vis.update_geometry(found)
    c = (model.aabb_min + model.aabb_max) / 2
    ctr.set_lookat(c)
    ctr.set_zoom(0.25 if np.linalg.norm(model.aabb_max - model.aabb_min) < 8 else 0.5)
    refresh("object found")
    print()


def on_ground(name, p_cam, est_T, xy, yaw, t):
    place(name, robots[name], (xy[0], xy[1], 0.0), yaw)
    show_frustum(est_T, "ground_arm_cam", (0.3, 0.9, 0.4))
    n = add_points(p_cam, est_T)
    refresh(f"{name} | sim time {t / 60:5.1f} min | captures {len(acc):5d} | points shown {n:,}")
    time.sleep(DELAY_S)


def on_crane(p_cam, est_T, xyz, t):
    if not state["crane_shown"]:
        vis.add_geometry(crane, reset_bounding_box=False)
        state["crane_shown"] = True
    place("crane", crane, xyz)
    show_frustum(est_T, "crane_head_cam", (0.3, 0.6, 1.0))
    n = add_points(p_cam, est_T)
    refresh(f"crane    | sim time {t / 60:5.1f} min | captures {len(acc):5d} | points shown {n:,}")
    time.sleep(DELAY_S)


print("searching ...")
res = run(stl, ROOT / "runs" / "watch" / "scan.ply", ROOT / "runs" / "watch" / "run", seed=seed, verbose=False,
          hooks={"on_patrol": on_patrol, "on_found": on_found, "on_ground": on_ground, "on_crane": on_crane})
print(f"\nscan finished: {res.get('captures', 0)} captures, {res.get('sim_time_s', 0) / 60:.1f} min simulated"
      " - close the window to exit")
while vis.poll_events():
    vis.update_renderer()
    time.sleep(0.02)
vis.destroy_window()
