"""Scan registration without trackers.

Each RTC360 scan sees most of the hangar (walls, floor, catwalks, roof). The hangar STL is
known (the only file the pipeline may read), so every scan is aligned to it:

  1. take the scan's points that lie near hangar structure at the estimated pose (the
     odometry / crane-encoder pose) and outside the object's box,
  2. point-to-plane ICP against points sampled on the hangar mesh, in two rounds
     (30 cm then 5 cm correspondence distance),
  3. keep the correction only if enough structure points fit (fitness) and the move is
     within what odometry error can explain.

Then the scans are refined against each other on the object itself (pairwise
point-to-plane ICP of each scan against the merged others, 2 cm), anchored by step 2.
"""
import numpy as np
import open3d as o3d
import trimesh

from sim.poses import transform


def hangar_reference(hmap, spacing=0.10, seed=0):
    m = hmap.mesh
    n = int(m.area / spacing ** 2)
    pts, fi = trimesh.sample.sample_surface_even(m, min(n, 3_000_000), seed=seed)
    keep = np.all((pts >= hmap.interior_min - 0.01) & (pts <= hmap.interior_max + 0.01), axis=1)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[keep]))
    pc.normals = o3d.utility.Vector3dVector(m.face_normals[fi[keep]])
    return pc


def _structure_points(p, T, hmap, roi, near=0.5, voxel=0.08, max_pts=300_000):
    p = np.asarray(p)
    if len(p) > 3_000_000:                         # plenty for 8 cm structure sampling
        p = p[::int(np.ceil(len(p) / 3_000_000))]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(p, np.float64))).voxel_down_sample(voxel)
    s = np.asarray(pc.points)
    w = transform(T, s)
    out = ~np.all((w >= roi[0] - 0.5) & (w <= roi[1] + 0.5), axis=1)
    s, w = s[out], w[out]
    keep = hmap.distance_to_structure(w) < near
    s = s[keep]
    if len(s) > max_pts:
        s = s[np.random.default_rng(0).choice(len(s), max_pts, replace=False)]
    return s


def _plane_rms(src_pc, ref, T, corr=0.10):
    """RMS point-to-plane distance (m) of the source (at pose T) to the reference."""
    s = np.asarray(src_pc.points) @ T[:3, :3].T + T[:3, 3]
    tree = o3d.geometry.KDTreeFlann(ref)
    rp, rn = np.asarray(ref.points), np.asarray(ref.normals)
    idx = np.array([tree.search_knn_vector_3d(q, 1)[1][0] for q in s[::50]])
    d = np.abs(np.einsum("ij,ij->i", s[::50] - rp[idx], rn[idx]))
    d = d[np.linalg.norm(s[::50] - rp[idx], axis=1) < corr]
    return float(np.sqrt(np.mean(d ** 2))) if len(d) else float("nan")


def register_to_hangar(captures, hmap, roi, ref=None, max_shift=0.3, max_rot_deg=2.0, min_fitness=0.5):
    ref = ref if ref is not None else hangar_reference(hmap)
    out, stats = [], {"aligned": 0, "rejected": 0, "rms_mm": []}
    est = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    for p, T, src in captures:
        s = _structure_points(p, T, hmap, roi)
        if len(s) < 1000:
            out.append((p, T, src))
            stats["rejected"] += 1
            continue
        src_pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(s))
        cur = T.copy()
        for corr, it in ((0.30, 30), (0.05, 40), (0.02, 30)):
            reg = o3d.pipelines.registration.registration_icp(
                src_pc, ref, corr, cur, est, o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=it))
            cur = reg.transformation
        # Reference is sampled every 10 cm, so point-to-point fitness is judged at 10 cm and the
        # fit quality as the point-to-plane residual of the final round.
        fit = o3d.pipelines.registration.evaluate_registration(src_pc, ref, 0.10, cur).fitness
        d = np.linalg.inv(T) @ cur
        ang = np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1)))
        if fit >= min_fitness and np.linalg.norm(d[:3, 3]) <= max_shift and ang <= max_rot_deg:
            out.append((p, cur, src + "+hangar"))
            stats["aligned"] += 1
            stats["rms_mm"].append(1000 * _plane_rms(src_pc, ref, cur))
        else:
            out.append((p, T, src))
            stats["rejected"] += 1
    stats["rms_mm"] = float(np.median(stats["rms_mm"])) if stats["rms_mm"] else float("nan")
    return out, stats


def refine_on_object(captures, roi, voxel=0.01, max_corr=0.02, max_shift=0.01, max_rot_deg=0.05):
    """Each scan against the merged others, on the object region only."""
    parts = []
    for p, T, _ in captures:
        w = transform(T, np.asarray(p, np.float64))
        w = w[np.all((w >= roi[0]) & (w <= roi[1]), axis=1)]
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(w)).voxel_down_sample(voxel)
        parts.append(np.asarray(pc.points))
    out, n_ok = [], 0
    est = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    for k, (p, T, src) in enumerate(captures):
        others = [q for j, q in enumerate(parts) if j != k and len(q)]
        if len(parts[k]) < 500 or not others:
            out.append((p, T, src))
            continue
        tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack(others))).voxel_down_sample(voxel)
        bb = o3d.geometry.AxisAlignedBoundingBox(parts[k].min(0) - 0.05, parts[k].max(0) + 0.05)
        tgt = tgt.crop(bb)
        if len(tgt.points) < 500:
            out.append((p, T, src))
            continue
        tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * voxel, max_nn=30))
        s = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(parts[k]))
        reg = o3d.pipelines.registration.registration_icp(s, tgt, max_corr, np.eye(4), est,
                                                          o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
        D = reg.transformation
        ang = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
        if reg.fitness > 0.3 and np.linalg.norm(D[:3, 3]) <= max_shift and ang <= max_rot_deg:
            out.append((p, D @ T, src + "+obj"))
            n_ok += 1
        else:
            out.append((p, T, src))
    return out, {"object_icp": n_ok}
