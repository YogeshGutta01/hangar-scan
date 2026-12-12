"""Point cloud output."""
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def write_ply(points: np.ndarray, path: Path, sensor_tag: np.ndarray | None = None):
    """Binary little-endian PLY with float32 x, y, z (+ optional uint8 sensor tag)."""
    fields = [("x", "f4"), ("y", "f4"), ("z", "f4")]
    if sensor_tag is not None:
        fields.append(("sensor", "u1"))
    v = np.empty(len(points), dtype=fields)
    v["x"], v["y"], v["z"] = points[:, 0], points[:, 1], points[:, 2]
    if sensor_tag is not None:
        v["sensor"] = sensor_tag
    PlyData([PlyElement.describe(v, "vertex")], byte_order="<").write(str(path))
