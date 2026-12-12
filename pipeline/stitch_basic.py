"""Step 4 stitching: place every capture at its ESTIMATED pose and merge.
Step 7 replaces the pose estimate (tracker) and adds ICP + pose-graph refinement."""
import numpy as np
import open3d as o3d

from sim.poses import transform


def stitch(captures, hmap, structure_margin=0.05, voxel=0.003):
    pts = np.vstack([transform(T, p) for p, T in captures if len(p)]) if captures else np.zeros((0, 3))
    if len(pts) == 0:
        return pts
    pts = pts[hmap.distance_to_structure(pts) > structure_margin]   # drop floor / walls
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pc = pc.voxel_down_sample(voxel)
    pc, _ = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    return np.asarray(pc.points)
