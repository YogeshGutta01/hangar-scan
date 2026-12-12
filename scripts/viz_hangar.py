"""Hangar cutaway for the 3D viewers: the real hangar STL with the roof and the two walls
nearest the viewer removed, so the catwalks, crane runways and crane stay visible.

    python scripts/viz_hangar.py      # just look at the hangar design
"""
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

ROOT = Path(__file__).resolve().parents[1]


def hangar_cutaway(hide_roof_above=24.6, hide_walls=("south", "west")):
    m = trimesh.load(ROOT / "assets/hangar.stl", force="mesh")
    c = m.triangles_center
    keep = c[:, 2] < hide_roof_above
    if "south" in hide_walls:
        keep &= c[:, 1] > -35.95
    if "west" in hide_walls:
        keep &= c[:, 0] > -39.95
    if "north" in hide_walls:
        keep &= c[:, 1] < 35.95
    if "east" in hide_walls:
        keep &= c[:, 0] < 39.95
    sub = m.submesh([np.where(keep)[0]], append=True)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(sub.vertices),
                                     o3d.utility.Vector3iVector(sub.faces))
    mesh.compute_vertex_normals()
    z = np.asarray(mesh.vertices)[:, 2]
    shade = 0.45 + 0.35 * (z / 31.0)[:, None]                   # darker floor, lighter structure
    col = np.clip(np.hstack([shade, shade * 1.02, shade * 1.08]), 0, 1)
    floor = z < 0.01
    col[floor] = (0.22, 0.24, 0.27)
    mesh.vertex_colors = o3d.utility.Vector3dVector(col)
    return mesh


if __name__ == "__main__":
    vis = o3d.visualization.Visualizer()
    vis.create_window("Hangar (cutaway: roof, south and west walls hidden)", width=1400, height=900)
    vis.get_render_option().background_color = np.array([0.08, 0.09, 0.11])
    vis.get_render_option().mesh_show_back_face = True
    vis.add_geometry(hangar_cutaway())
    ctr = vis.get_view_control()
    ctr.set_lookat((0, 0, 8))
    ctr.set_front((-0.55, -0.7, 0.45))
    ctr.set_up((0, 0, 1))
    ctr.set_zoom(0.6)
    vis.run()
    vis.destroy_window()
