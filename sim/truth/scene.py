"""Ground-truth scene for the simulated sensors.

THIS IS THE ONLY SIMULATOR MODULE THAT LOADS THE OBJECT STL.
It exists so simulated sensors have something to measure. The pipeline (pipeline/)
never imports it and never sees labels, meshes or true poses from it: it only gets
the noisy points that sim/sensors.py returns.
"""
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

HANGAR = 0
OBJECT = 1


def _to_o3d(mesh: trimesh.Trimesh) -> o3d.t.geometry.TriangleMesh:
    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32))
    m.triangle.indices = o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.int32))
    return m


class TruthScene:
    """Hangar + object in one Embree ray scene (via Open3D)."""

    def __init__(self, hangar_stl: Path, object_stl: Path | None = None):
        self.hangar = trimesh.load(hangar_stl, force="mesh")
        self.object = trimesh.load(object_stl, force="mesh") if object_stl else None
        self._scene = o3d.t.geometry.RaycastingScene()
        self._ids = {}
        self._ids[self._scene.add_triangles(_to_o3d(self.hangar))] = HANGAR
        if self.object is not None:
            self._ids[self._scene.add_triangles(_to_o3d(self.object))] = OBJECT

    def raycast(self, origins: np.ndarray, dirs: np.ndarray):
        """Cast rays. origins/dirs: (N,3) world frame, dirs unit length.

        Returns t (N,) distance (inf on miss), normals (N,3) world, label (N,) HANGAR/OBJECT/-1.
        """
        rays = np.hstack([origins, dirs]).astype(np.float32)
        ans = self._scene.cast_rays(o3d.core.Tensor(rays))
        t = ans["t_hit"].numpy().astype(np.float64)
        normals = ans["primitive_normals"].numpy().astype(np.float64)
        gid = ans["geometry_ids"].numpy()
        label = np.full(len(t), -1, dtype=np.int8)
        for g, lab in self._ids.items():
            label[gid == g] = lab
        return t, normals, label
