"""Self-scoring with the judges' rules (development only; loads the object STL).

  * cloud points farther than 100 mm from the true surface are dropped
  * RMS error is over the kept points (0-100 mm)
  * a surface sample is covered if a kept point lies within 3 mm of it
  * coverage is area-weighted (even surface samples)

    python eval/score.py object.stl scan.ply
"""
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from plyfile import PlyData
from scipy.spatial import cKDTree


def load_ply(path):
    v = PlyData.read(str(path))["vertex"]
    return np.stack([v["x"], v["y"], v["z"]], axis=1).astype(float)


def score(object_stl, pts, n_samples=400_000, seed=0):
    mesh = trimesh.load(object_stl, force="mesh")
    if len(pts) == 0:
        return {"coverage_3mm": 0.0, "coverage_100mm": 0.0, "rms_mm": float("nan"), "points": 0, "kept": 0}
    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3d.core.Tensor(np.asarray(mesh.vertices, np.float32))
    m.triangle.indices = o3d.core.Tensor(np.asarray(mesh.faces, np.int32))
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(m)
    d = sc.compute_distance(o3d.core.Tensor(pts.astype(np.float32))).numpy().astype(float)
    kept = pts[d <= 0.100]
    rms = float(1000 * np.sqrt(np.mean(d[d <= 0.100] ** 2))) if len(kept) else float("nan")
    samples, _ = trimesh.sample.sample_surface(mesh, n_samples, seed=seed)
    if len(kept):
        dc, _ = cKDTree(kept).query(samples, distance_upper_bound=0.101)
    else:
        dc = np.full(len(samples), np.inf)
    return {
        "coverage_3mm": float(np.mean(dc <= 0.003)),
        "coverage_100mm": float(np.mean(dc <= 0.100)),
        "rms_mm": rms,
        "points": int(len(pts)),
        "kept": int(len(kept)),
        "area_m2": float(mesh.area),
    }


def fmt(s):
    return (f"coverage {100 * s['coverage_3mm']:.1f}% @3mm, {100 * s['coverage_100mm']:.1f}% @100mm | "
            f"RMS {s['rms_mm']:.2f} mm | {s['kept']:,}/{s['points']:,} points kept")


if __name__ == "__main__":
    print(fmt(score(Path(sys.argv[1]), load_ply(Path(sys.argv[2])))))
