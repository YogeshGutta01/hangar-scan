"""Step 4 stitching: place every capture at its ESTIMATED pose and merge.
Step 7 replaces the pose estimate (tracker) and adds ICP + pose-graph refinement."""
import itertools
import os
from pathlib import Path

import numpy as np
import open3d as o3d

from sim.poses import transform

SPILL_DIR = None        # set by run(): captures are kept on disk there (memory-mapped)
_spill_n = itertools.count()


def compact(pts, voxel=0.003):
    """Thin one capture to one point per 3 mm voxel (sensor frame) and store as float32.
    Every surface point stays within ~2 mm of a kept point, inside the 3 mm scoring
    threshold. With SPILL_DIR set, the capture goes to disk and comes back memory-mapped,
    so an aircraft's thousands of captures do not have to fit in RAM."""
    if len(pts) == 0:
        return np.zeros((0, 3), np.float32)
    parts = []
    for i in range(0, len(pts), 4_000_000):          # chunks: a 3 mm scan can hold 50 M+ points
        c = np.asarray(pts[i:i + 4_000_000], np.float64)
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(c)).voxel_down_sample(voxel)
        parts.append(np.asarray(pc.points, dtype=np.float32))
    out = np.vstack(parts)
    del parts
    if SPILL_DIR is None:
        return out
    Path(SPILL_DIR).mkdir(parents=True, exist_ok=True)
    f = Path(SPILL_DIR) / f"cap_{os.getpid()}_{next(_spill_n):06d}.npy"
    np.save(f, out)
    return np.load(f, mmap_mode="r")


def _world_box(p, T):
    """Axis-aligned world box of a capture (from its sensor-frame box corners)."""
    lo, hi = np.asarray(p.min(0), float), np.asarray(p.max(0), float)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    w = transform(T, corners)
    return w.min(0), w.max(0)


def _spill(arr):
    if SPILL_DIR is None:
        return arr
    Path(SPILL_DIR).mkdir(parents=True, exist_ok=True)
    f = Path(SPILL_DIR) / f"crop_{os.getpid()}_{next(_spill_n):06d}.npy"
    np.save(f, arr)
    return np.load(f, mmap_mode="r")


def stitch(captures, hmap, out, structure_margin=0.05, voxel=0.003, tile=2.0, roi=None):
    """Place captures at their estimated poses and merge into one PLY at `out`.
    Works tile by tile (2 m cubes): each tile gathers the points of the captures that reach
    into it, removes hangar structure, thins to 3 mm voxels and drops statistical outliers,
    then is appended to the file. Memory stays at one tile, so an aircraft fits.
    Returns the number of points written."""
    caps = [(p, T) for p, T, *_ in captures if len(p)]
    if roi is not None:          # keep the object region only (a laser scan also holds the whole hangar)
        cropped = []
        for p, T in caps:
            keep = []
            for i in range(0, len(p), 5_000_000):
                w = transform(T, np.asarray(p[i:i + 5_000_000], np.float64))
                keep.append(w[np.all((w >= roi[0]) & (w <= roi[1]), axis=1)].astype(np.float32))
            w = np.vstack(keep)
            del keep
            if len(w):
                cropped.append((_spill(w), np.eye(4)))
        caps = cropped
    out = Path(out)
    body = out.with_suffix(out.suffix + ".body")
    n = 0
    if caps:
        # Bucket every capture's points by 2 m tile once (world frame, sorted by tile key,
        # spilled to disk); then each tile takes its slice from each capture.
        boxes = [_world_box(p, T) for p, T in caps]
        lo = np.min([b[0] for b in boxes], axis=0)
        hi = np.max([b[1] for b in boxes], axis=0)
        dims = np.floor((hi - lo) / tile).astype(np.int64) + 1
        buckets = []
        for p, T in caps:
            keys_all, pts_all = [], []
            for i in range(0, len(p), 5_000_000):
                w = transform(T, np.asarray(p[i:i + 5_000_000], np.float64))
                ijk = np.clip(np.floor((w - lo) / tile).astype(np.int64), 0, dims - 1)
                keys_all.append((ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2])
                pts_all.append(w.astype(np.float32))
            keys, w = np.concatenate(keys_all), np.vstack(pts_all)
            del keys_all, pts_all
            order = np.argsort(keys, kind="stable")
            keys, w = keys[order], _spill(w[order])
            uk, start = np.unique(keys, return_index=True)
            end = np.append(start[1:], len(keys))
            buckets.append((w, dict(zip(uk.tolist(), zip(start.tolist(), end.tolist())))))
            del keys, order
        all_keys = sorted(set().union(*(b[1].keys() for b in buckets)))
        with body.open("wb") as f:
            for key in all_keys:
                parts = [np.asarray(w[b[0]:b[1]], np.float64) for w, d in buckets if (b := d.get(key))]
                pts = np.vstack(parts)
                pts = pts[hmap.distance_to_structure(pts) > structure_margin]   # drop floor / walls
                if len(pts) < 20:
                    continue
                pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)).voxel_down_sample(voxel)
                pc, _ = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
                q = np.asarray(pc.points, dtype="<f4")
                f.write(q.tobytes())
                n += len(q)
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {n}\nproperty float x\nproperty float y\nproperty float z\nend_header\n").encode()
    with out.open("wb") as f:
        f.write(header)
        if n:
            with body.open("rb") as b:
                while chunk := b.read(1 << 24):
                    f.write(chunk)
    body.unlink(missing_ok=True)
    return n
