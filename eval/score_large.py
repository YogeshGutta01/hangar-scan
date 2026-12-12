"""Self-score for very large clouds (an aircraft: 100M+ points), same rules as score.py,
streamed in chunks so it fits in a few GB of memory.

    python eval/score_large.py object.stl scan.ply

  * RMS over points within 100 mm of the true surface (all points, chunk by chunk)
  * coverage 3 mm: a surface sample is covered when a kept point lies within 3 mm
    (each point marks the samples within 3 mm of it: query of the sample tree, k = 8)
  * coverage 100 mm: kept points thinned to 2 cm voxels, then nearest-point query
    from each sample (threshold widened by the voxel half-diagonal, 17 mm)
"""
import sys

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree


def ply_points(path):
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            head += f.readline()
    n = int([ln for ln in head.decode().splitlines() if ln.startswith("element vertex")][0].split()[-1])
    props = [ln for ln in head.decode().splitlines() if ln.startswith("property")]
    assert props[:3] == ["property float x", "property float y", "property float z"] and len(props) == 3, props
    return np.memmap(path, dtype=np.float32, mode="r", offset=len(head), shape=(n, 3))


def score_large(object_stl, ply, n_samples=400_000, chunk=5_000_000, seed=0):
    mesh = trimesh.load(object_stl, force="mesh")
    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3d.core.Tensor(np.asarray(mesh.vertices, np.float32))
    m.triangle.indices = o3d.core.Tensor(np.asarray(mesh.faces, np.int32))
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(m)
    samples, _ = trimesh.sample.sample_surface(mesh, n_samples, seed=seed)
    stree = cKDTree(samples)
    cov3 = np.zeros(n_samples, bool)
    pts = ply_points(ply)
    sq, kept, vox = 0.0, 0, set()
    for i in range(0, len(pts), chunk):
        p = np.array(pts[i:i + chunk], dtype=np.float32, order="C")
        d = sc.compute_distance(o3d.core.Tensor(p)).numpy()
        k = d <= 0.100
        sq += float(np.sum(d[k].astype(np.float64) ** 2))
        kept += int(k.sum())
        pk = p[k].astype(np.float64)
        dd, jj = stree.query(pk, k=8, distance_upper_bound=0.003)
        cov3[jj[np.isfinite(dd)]] = True
        vox.update(map(tuple, np.unique(np.floor(pk / 0.02).astype(np.int32), axis=0)))
        print(f"  {min(i + chunk, len(pts)):,}/{len(pts):,} points", flush=True)
    centers = (np.array(list(vox), float) + 0.5) * 0.02 if vox else np.zeros((0, 3))
    dc, _ = cKDTree(centers).query(samples, distance_upper_bound=0.12) if len(centers) else (np.full(n_samples, np.inf), None)
    return {"coverage_3mm": float(cov3.mean()), "coverage_100mm": float(np.mean(dc <= 0.100 + 0.017)),
            "rms_mm": 1000 * float(np.sqrt(sq / max(kept, 1))), "points": int(len(pts)), "kept": kept,
            "area_m2": float(mesh.area)}


if __name__ == "__main__":
    s = score_large(sys.argv[1], sys.argv[2])
    print(f"coverage {100 * s['coverage_3mm']:.1f}% @3mm, {100 * s['coverage_100mm']:.1f}% @100mm | "
          f"RMS {s['rms_mm']:.2f} mm | {s['kept']:,}/{s['points']:,} points kept | area {s['area_m2']:.0f} m2")
