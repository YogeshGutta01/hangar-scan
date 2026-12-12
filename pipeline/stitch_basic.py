"""Step 4 stitching: place every capture at its ESTIMATED pose and merge.
Step 7 replaces the pose estimate (tracker) and adds ICP + pose-graph refinement."""
import numpy as np
import open3d as o3d

from sim.poses import transform


def compact(pts, voxel=0.002):
    """Thin one capture to one point per 2 mm voxel (sensor frame) and store as float32.
    Keeps memory bounded on large scans (thousands of captures); the 3 mm scoring
    threshold is unaffected."""
    if len(pts) == 0:
        return pts.astype(np.float32)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)).voxel_down_sample(voxel)
    return np.asarray(pc.points, dtype=np.float32)


def stitch(captures, hmap, structure_margin=0.05, voxel=0.003):
    parts = [transform(T, p.astype(np.float64)) for p, T in captures if len(p)]
    pts = np.vstack(parts) if parts else np.zeros((0, 3))
    if len(pts) == 0:
        return pts
    pts = pts[hmap.distance_to_structure(pts) > structure_margin]   # drop floor / walls
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pc = pc.voxel_down_sample(voxel)
    pc, _ = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    return np.asarray(pc.points)
