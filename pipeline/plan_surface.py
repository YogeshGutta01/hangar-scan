"""Step 6: surface-driven views for the ground units on LARGE objects.

The Step 4 shell (rings around the bounding box) works for small objects, but for an aircraft
the box is 68 x 60 m and most of the surface is far from it. Here views come from the sensed
surface itself:

1. Thin the overview-lidar object points to one target per `spacing` m (0.5 m ~ the M130
   footprint at 1 m with overlap) and estimate a normal for each from its neighbours.
2. Orient each normal towards free space (the side the lidars saw through). For thin parts
   whose back side is still unknown (e.g. the underside of a wing, seen only from above, with
   free space seen 1.5 m below it) a second target is added on the back side.
3. Camera = target + standoff * normal. If that is above what the arm can reach, the camera
   is lowered to the reach limit and looks up at the target, as long as the range and the
   incidence angle stay inside the camera's limits.
4. Views are ordered by bearing around the object so the AMR drives a loop.
"""
import numpy as np
import open3d as o3d

from pipeline.search import CoarseModel
from sim.poses import look_at


def _state_at(model, pts):
    idx = np.floor((pts - model.origin) / model.voxel).astype(int)
    ok = np.all((idx >= 0) & (idx < model.shape), axis=1)
    out = np.full(len(pts), CoarseModel.FREE, np.int8)
    out[ok] = model.state[tuple(idx[ok].T)]
    return out


def surface_views(model, spacing=0.5, standoff=1.0, min_cam_z=0.25, max_cam_z=2.6,
                  max_range=1.8, max_incidence_deg=60.0):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(model.points)).voxel_down_sample(0.1)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.4, max_nn=30))
    full = o3d.geometry.PointCloud(pc)
    pc = pc.voxel_down_sample(spacing)
    tree = o3d.geometry.KDTreeFlann(full)
    P = np.asarray(pc.points)
    N = np.array([np.asarray(full.normals)[tree.search_knn_vector_3d(p, 1)[1][0]] for p in P])
    probe = 0.3
    out_s = _state_at(model, P + probe * N)
    in_s = _state_at(model, P - probe * N)
    flip = (in_s == CoarseModel.FREE) & (out_s != CoarseModel.FREE)
    N[flip] *= -1
    out_s, in_s = np.where(flip, in_s, out_s), np.where(flip, out_s, in_s)
    targets = [(P, N)]
    # far side never seen: add it only for thin parts, i.e. where the lidars saw through to
    # free space 1.5 m behind the surface (a wing), not inside a closed body (a fuselage)
    far = _state_at(model, P - 1.5 * N)
    back = (in_s == CoarseModel.UNKNOWN) & (far == CoarseModel.FREE)
    targets.append((P[back], -N[back]))
    views, c = [], (model.aabb_min + model.aabb_max) / 2
    cos_max = np.cos(np.radians(max_incidence_deg))
    for PP, NN in targets:
        for p, n in zip(PP, NN):
            eye = p + standoff * n
            if eye[2] < min_cam_z:
                continue
            if eye[2] > max_cam_z:
                eye = np.array([eye[0], eye[1], max_cam_z])
            d = p - eye
            r = np.linalg.norm(d)
            if r > max_range or r < 0.5 or -np.dot(d / r, n) < cos_max:
                continue
            views.append(look_at(eye, p))
    ang = np.array([np.arctan2(T[1, 3] - c[1], T[0, 3] - c[0]) for T in views])
    return [views[i] for i in np.argsort(ang)]
