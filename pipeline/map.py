"""Everything the pipeline knows a priori: the hangar STL (allowed by the rules)."""
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh


class HangarMap:
    def __init__(self, hangar_stl: Path):
        self.mesh = trimesh.load(hangar_stl, force="mesh")
        m = o3d.t.geometry.TriangleMesh()
        m.vertex.positions = o3d.core.Tensor(np.asarray(self.mesh.vertices, np.float32))
        m.triangle.indices = o3d.core.Tensor(np.asarray(self.mesh.faces, np.int32))
        self._scene = o3d.t.geometry.RaycastingScene()
        self._scene.add_triangles(m)
        # second scene without the floor triangles: distance to walls, stairs, columns only
        tri = self.mesh.triangles
        floor = tri[:, :, 2].max(axis=1) <= 1e-3  # whole floor slab (top, bottom and sides)
        m2 = o3d.t.geometry.TriangleMesh()
        m2.vertex.positions = o3d.core.Tensor(np.asarray(self.mesh.vertices, np.float32))
        m2.triangle.indices = o3d.core.Tensor(np.asarray(self.mesh.faces[~floor], np.int32))
        self._no_floor = o3d.t.geometry.RaycastingScene()
        self._no_floor.add_triangles(m2)
        # interior clear floor 80 x 72 m, floor z = 0, ridge 31 m (hangar spec)
        self.interior_min = np.array([-40.0, -36.0, 0.0])
        self.interior_max = np.array([40.0, 36.0, 31.0])

    def distance_to_structure(self, pts: np.ndarray) -> np.ndarray:
        """Unsigned distance (m) from each point to the nearest hangar surface."""
        q = o3d.core.Tensor(pts.astype(np.float32))
        d = self._scene.compute_distance(q).numpy().astype(float)
        # Open3D's closest-point query on the hangar's very large floor and wall triangles is
        # off by up to ~4 cm (float32). The floor is the plane z = 0 and the inner walls are the
        # faces of the 80 x 72 m clear box (hangar spec), so use those planes exactly.
        on_floor = self.inside(pts + [0, 0, 1e-3]) | (np.abs(pts[:, 2]) < 0.5)
        on_floor &= np.all((pts[:, :2] > self.interior_min[:2]) & (pts[:, :2] < self.interior_max[:2]), axis=1)
        d[on_floor] = np.minimum(d[on_floor], np.abs(pts[on_floor, 2]))
        # Same for the four inner wall faces (interior clear box 80 x 72 m, hangar spec).
        inside_xy = np.all((pts[:, :2] > self.interior_min[:2] - 0.5) & (pts[:, :2] < self.interior_max[:2] + 0.5), axis=1)
        low = inside_xy & (pts[:, 2] < self.interior_max[2])
        if low.any():
            q = pts[low, :2]
            walls = np.minimum(np.abs(q - self.interior_min[:2]), np.abs(q - self.interior_max[:2])).min(axis=1)
            d[low] = np.minimum(d[low], walls)
        return d

    def distance_to_fixtures(self, pts: np.ndarray) -> np.ndarray:
        """Distance (m) to the hangar structure other than the floor (walls, stairs, columns)."""
        q = o3d.core.Tensor(pts.astype(np.float32))
        return self._no_floor.compute_distance(q).numpy().astype(float)

    def inside(self, pts: np.ndarray) -> np.ndarray:
        return np.all((pts > self.interior_min) & (pts < self.interior_max), axis=1)

    def raycast(self, origins, dirs):
        rays = np.hstack([origins, dirs]).astype(np.float32)
        return self._scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().astype(float)
