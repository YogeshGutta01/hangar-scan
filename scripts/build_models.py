"""Build the viewer's product models (rule 16: real product models, not boxes).

MiR600: the manufacturer-derived mesh from the match_mobile_robotics ROS description
(github.com/match-ROS/match_mobile_robotics, mir_description, BSD licence, (c) DFKI GmbH),
placed as in its URDF (rpy = (pi/2, 0, pi/2)), decimated for the browser.

Run once: python scripts/build_models.py /path/to/mir_description
Writes web/static/models/mir600.stl (footprint centred on the origin, floor at z = 0).
The Ewellix LIFTKIT column and the Leica RTC360 have no public CAD; the viewer builds them
from their datasheet dimensions (web/static/viewer.js, makeLiftKit / makeRTC360).
"""
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

src = Path(sys.argv[1]) / "meshes" / "visual" / "mir_600_base.stl"
out = Path(__file__).resolve().parents[1] / "web" / "static" / "models" / "mir600.stl"
m = trimesh.load(src, force="mesh")
Rx = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
Rz = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1])
m.apply_transform(Rz @ Rx)
lo, hi = m.bounds
m.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
o = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices), o3d.utility.Vector3iVector(m.faces))
o = o.simplify_quadric_decimation(target_number_of_triangles=12000)
d = trimesh.Trimesh(np.asarray(o.vertices), np.asarray(o.triangles))
out.parent.mkdir(parents=True, exist_ok=True)
d.export(out)
print(out, len(d.faces), d.bounds.round(3).tolist())
