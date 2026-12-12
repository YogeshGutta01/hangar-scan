"""Step 4 stitching: place every capture at its ESTIMATED pose and merge.
Step 7 replaces the pose estimate (tracker) and adds ICP + pose-graph refinement."""
import numpy as np
import open3d as o3d

from sim.poses import transform


def compact(pts, voxel=0.003):
    """Thin one capture to one point per 3 mm voxel (sensor frame) and store as float32.
    Keeps memory bounded on large scans (thousands of captures). Every surface point stays
    within ~2 mm of a kept point, inside the 3 mm scoring threshold."""
    if len(pts) == 0:
        return pts.astype(np.float32)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)).voxel_down_sample(voxel)
    return np.asarray(pc.points, dtype=np.float32)


def stitch(captures, hmap, structure_margin=0.05, voxel=0.003, chunk=50):
    """Place captures at their estimated poses and merge, in chunks so that thousands of
    captures (an aircraft) fit in memory: each chunk is cleaned (structure removed, 3 mm
    voxels, statistical outliers) and merged into the running cloud."""
    merged = o3d.geometry.PointCloud()
    for i in range(0, len(captures), chunk):
        parts = [transform(c[1], c[0].astype(np.float64)) for c in captures[i:i + chunk] if len(c[0])]
        if not parts:
            continue
        pts = np.vstack(parts)
        pts = pts[hmap.distance_to_structure(pts) > structure_margin]   # drop floor / walls
        if len(pts) == 0:
            continue
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)).voxel_down_sample(voxel)
        pc, _ = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        merged += pc
        if (i // chunk) % 10 == 9:
            merged = merged.voxel_down_sample(voxel)
    merged = merged.voxel_down_sample(voxel)
    return np.asarray(merged.points)
