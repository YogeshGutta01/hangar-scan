"""Step 7: refine captures that have no tracker pose.

Captures posed by a laser tracker are accurate to well under a millimetre, so they form the
reference. Each capture that only has an odometry (or crane encoder) pose is aligned to that
reference with point-to-plane ICP, starting from its odometry pose. The correction is kept
only when the overlap is good and the move is within what odometry error can explain.
"""
import numpy as np
import open3d as o3d

from sim.poses import transform


def _pc(pts, voxel):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)).voxel_down_sample(voxel)
    return pc


def refine(captures, voxel=0.005, max_corr=0.04, min_fitness=0.3, max_shift=0.08):
    tracked = [c for c in captures if c[2].startswith("tracker") and len(c[0])]
    others = [c for c in captures if not c[2].startswith("tracker") and len(c[0])]
    stats = {"tracker": len(tracked), "icp_ok": 0, "icp_rejected": 0, "no_reference": 0}
    if not others:
        return captures, stats
    if not tracked:
        stats["no_reference"] = len(others)
        return captures, stats
    if len(tracked) > 600:          # aircraft-size scans: coarser reference to bound memory
        voxel = 0.01
    # reference: tracker-posed captures near the ones to align, merged chunk by chunk
    lo = np.min([transform(T, p[::50].astype(np.float64)).min(0) for p, T, _ in others], axis=0) - 0.5
    hi = np.max([transform(T, p[::50].astype(np.float64)).max(0) for p, T, _ in others], axis=0) + 0.5
    ref = o3d.geometry.PointCloud()
    for p, T, _ in tracked:
        w = transform(T, p.astype(np.float64))
        w = w[np.all((w > lo) & (w < hi), axis=1)]
        if len(w):
            ref += _pc(w, voxel)
    ref = ref.voxel_down_sample(voxel)
    ref.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * voxel, max_nn=30))
    out = []
    for p, T, src in captures:
        if src.startswith("tracker") or not len(p):
            out.append((p, T, src))
            continue
        s = _pc(transform(T, p.astype(np.float64)), voxel)
        bb = s.get_axis_aligned_bounding_box()
        bb = o3d.geometry.AxisAlignedBoundingBox(bb.min_bound - 0.2, bb.max_bound + 0.2)
        local = ref.crop(bb)                    # small target: ICP builds its tree per call
        if len(local.points) < 100:
            out.append((p, T, src))
            stats["icp_rejected"] += 1
            continue
        reg = o3d.pipelines.registration.registration_icp(
            s, local, max_corr, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
        shift = np.linalg.norm(reg.transformation[:3, 3])
        if reg.fitness >= min_fitness and shift <= max_shift:
            out.append((p, reg.transformation @ T, src + "+icp"))
            stats["icp_ok"] += 1
        else:
            out.append((p, T, src))
            stats["icp_rejected"] += 1
    return out, stats


def refine_scale(captures, voxel=0.004, max_corr=0.01, iterations=2, max_scale_err=0.006, samples=1500):
    """Each Zivid capture carries its own small scale (trueness) error, up to 0.35 % of the
    range. Overlapping captures have independent errors, so the merged cloud averages them
    out. Each capture's scale about its camera centre is re-estimated against the merged
    cloud of all OTHER captures (point-to-plane, closed form):
        s = sum(((q - c).n)(Rp.n)) / sum((Rp.n)^2)
    Poses stay fixed; only the range scale changes."""
    from scipy.spatial import cKDTree
    caps = [list(c) for c in captures]
    for _ in range(iterations):
        parts, owners = [], []
        for k, (p, T, _) in enumerate(caps):
            if len(p):
                w = np.asarray(_pc(transform(T, p.astype(np.float64)), voxel).points)
                parts.append(w)
                owners.append(np.full(len(w), k))
        if not parts:
            break
        allp, owner = np.vstack(parts), np.concatenate(owners)
        ref = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(allp))
        ref.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * voxel, max_nn=20))
        nrm = np.asarray(ref.normals)
        tree = cKDTree(allp)
        for k, (p, T, src) in enumerate(caps):
            if len(p) < 200:
                continue
            sel = np.random.default_rng(k).choice(len(p), min(len(p), samples), replace=False)
            Rp = p[sel].astype(np.float64) @ T[:3, :3].T
            c = T[:3, 3]
            d, j = tree.query(Rp + c, k=8, distance_upper_bound=max_corr)
            valid = np.isfinite(d) & (owner[np.minimum(j, len(owner) - 1)] != k)
            first = np.argmax(valid, axis=1)
            has = valid[np.arange(len(first)), first]
            if has.sum() < 200:
                continue
            jj = j[np.arange(len(first)), first][has]
            n = nrm[jj]
            a = np.einsum("ij,ij->i", Rp[has], n)
            num = np.sum(np.einsum("ij,ij->i", allp[jj] - c, n) * a)
            den = np.sum(a * a)
            if den > 0 and abs(num / den - 1) <= max_scale_err:
                caps[k][0] = (p.astype(np.float64) * (num / den)).astype(np.float32)
    return [tuple(c) for c in caps]
