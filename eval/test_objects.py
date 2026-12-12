"""Self-made test objects (development only). Each is placed at a random legal pose.

Never imported by pipeline/. Used by demos and the overnight batch (Step 5).
"""
from pathlib import Path

import numpy as np
import trimesh


def bracket():
    """20 cm L-bracket, 5 mm thick plates."""
    a = trimesh.creation.box((0.20, 0.10, 0.005))
    a.apply_translation((0.10, 0.05, 0.0025))
    b = trimesh.creation.box((0.005, 0.10, 0.15))
    b.apply_translation((0.0025, 0.05, 0.075))
    return trimesh.util.concatenate([a, b])


def cavity_box():
    """2 x 1.5 x 1 m box on 0.3 m legs with a 1 x 0.8 x 0.4 m cavity in its underside."""
    outer = trimesh.creation.box((2.0, 1.5, 1.0))
    outer.apply_translation((0, 0, 0.8))
    cav = trimesh.creation.box((1.0, 0.8, 0.4))
    cav.apply_translation((0, 0, 0.5))
    body = outer.difference(cav) if _has_manifold() else outer
    legs = []
    for sx in (-0.9, 0.9):
        for sy in (-0.65, 0.65):
            leg = trimesh.creation.box((0.1, 0.1, 0.3))
            leg.apply_translation((sx, sy, 0.15))
            legs.append(leg)
    return trimesh.util.concatenate([body] + legs)


def _has_manifold():
    try:
        import manifold3d  # noqa: F401
        return True
    except ImportError:
        return False


def tilted_plate():
    """5 x 2 m plate, 3 cm thick, tilted 30 deg, lowest edge 0.5 m above the floor."""
    p = trimesh.creation.box((5.0, 2.0, 0.03))
    p.apply_transform(trimesh.transformations.rotation_matrix(np.radians(30), (0, 1, 0)))
    p.apply_translation((0, 0, 0.5 - p.bounds[0, 2]))
    return p


def pipe():
    """3 m pipe, 0.3 m outer diameter, on two 0.4 m stands."""
    tube = trimesh.creation.annulus(r_min=0.13, r_max=0.15, height=3.0)
    tube.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0)))
    tube.apply_translation((0, 0, 0.55))
    stands = []
    for x in (-1.0, 1.0):
        s = trimesh.creation.box((0.1, 0.2, 0.4))
        s.apply_translation((x, 0, 0.2))
        stands.append(s)
    return trimesh.util.concatenate([tube] + stands)


OBJECTS = {"bracket": bracket, "cavity_box": cavity_box, "tilted_plate": tilted_plate, "pipe": pipe}


def place(mesh, rng, margin=2.0, near_wall=False):
    """Random yaw and floor position, at least `margin` m from the walls."""
    m = mesh.copy()
    m.apply_transform(trimesh.transformations.rotation_matrix(rng.uniform(0, 2 * np.pi), (0, 0, 1)))
    m.apply_translation((0, 0, -m.bounds[0, 2]))
    half = (m.bounds[1, :2] - m.bounds[0, :2]) / 2
    lim = np.array([40.0, 36.0]) - margin - half
    if near_wall:
        xy = np.array([rng.uniform(-lim[0], lim[0]), lim[1] * rng.choice([-1, 1])])
    else:
        xy = rng.uniform(-lim, lim)
    m.apply_translation((*(xy - m.bounds[:, :2].mean(0)), 0))
    return m


def make(name, out_dir: Path, seed=0, near_wall=False) -> Path:
    rng = np.random.default_rng(seed)
    mesh = place(OBJECTS[name](), rng, near_wall=near_wall)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}_{seed}.stl"
    mesh.export(path)
    return path
