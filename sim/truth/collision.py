"""Collision checks against the hangar, the object (truth side) and other robots.

Lives in sim/truth/ because it needs the object mesh. The pipeline never uses it
for planning; the planner only knows sensed geometry. The simulator calls it on
every move to detect, stop and log collisions (rule 17).
"""
import numpy as np
import trimesh


def _contacts(manager, mesh, T, body):
    hit, data = manager.in_collision_single(mesh, transform=T, return_data=True)
    out = []
    if hit:
        for c in data:
            other = next(n for n in c.names if n != "__external")
            out.append({"body": body, "with": other, "point": np.round(c.point, 3).tolist()})
    return out


class CollisionChecker:
    def __init__(self, hangar: trimesh.Trimesh, obj: trimesh.Trimesh | None = None):
        self.world = trimesh.collision.CollisionManager()
        self.world.add_object("hangar", hangar)
        if obj is not None:
            self.world.add_object("object", obj)
        self.meshes: dict[str, trimesh.Trimesh] = {}
        self.poses: dict[str, np.ndarray] = {}

    def place(self, name: str, mesh: trimesh.Trimesh, T: np.ndarray):
        """Register or move a robot body so other robots collide with it."""
        self.meshes[name], self.poses[name] = mesh, np.asarray(T)

    def check(self, name: str, mesh: trimesh.Trimesh, T: np.ndarray):
        """All contacts of one body at pose T with hangar, object and other robots."""
        hits = _contacts(self.world, mesh, T, name)
        others = trimesh.collision.CollisionManager()
        for n, m in self.meshes.items():
            if n != name:
                others.add_object(n, m, transform=self.poses[n])
        if self.meshes.keys() - {name}:
            hits += _contacts(others, mesh, T, name)
        return hits

    def check_path(self, name, mesh, poses, log=None, t0=0.0, dt=0.0):
        """Check poses in order, stop at the first contact.

        Returns (ok, index_of_last_safe_pose, hits). Every contact is written to the log.
        """
        for i, T in enumerate(poses):
            hits = self.check(name, mesh, T)
            if hits:
                if log is not None:
                    for h in hits:
                        log.event("collision", t=round(t0 + i * dt, 3), **h)
                return False, i - 1, hits
        return True, len(poses) - 1, []
