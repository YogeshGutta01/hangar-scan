"""The simulated world as the pipeline is allowed to see it.

The pipeline gets a World and may only:
  * ask a sensor for a capture  -> noisy points in that sensor's own frame
  * read each fixed sensor's *calibrated* pose (true pose + survey error, fixed per run)
It never gets the object mesh, labels or true poses.
"""
from pathlib import Path

import numpy as np

from sim.sensors import make_sensor
from sim.truth.scene import TruthScene


def _perturb(T, rng, pos_sigma_m, ang_sigma_deg):
    from scipy.spatial.transform import Rotation as R
    E = np.eye(4)
    E[:3, :3] = R.from_rotvec(rng.normal(0, np.radians(ang_sigma_deg), 3)).as_matrix()
    E[:3, 3] = rng.normal(0, pos_sigma_m, 3)
    return E @ T


class World:
    def __init__(self, hangar_stl: Path, object_stl: Path, sensor_cfgs: dict, seed: int = 0):
        self._rng = np.random.default_rng(seed)
        self._scene = TruthScene(hangar_stl, object_stl)  # private: pipeline must not touch
        self.sensor_cfgs = sensor_cfgs
        self.truth_poses = []      # true scanner poses, for debugging/eval only
        self._sensors: dict[str, object] = {}
        self._true_pose: dict[str, np.ndarray] = {}
        self.calibrated_pose: dict[str, np.ndarray] = {}
        self.time_s = 0.0

    def install_fixed(self, name: str, cfg_id: str, world_T_sensor: np.ndarray,
                      survey_pos_sigma_m=0.002, survey_ang_sigma_deg=0.02):
        """Mount a fixed sensor. Its pose is surveyed once at install (e.g. with the laser
        tracker), so the pipeline gets the true pose plus a small fixed survey error."""
        self._sensors[name] = make_sensor(self.sensor_cfgs[cfg_id], rng=self._rng)
        self._true_pose[name] = np.asarray(world_T_sensor, float)
        self.calibrated_pose[name] = _perturb(world_T_sensor, self._rng, survey_pos_sigma_m, survey_ang_sigma_deg)

    def capture(self, name: str, **kw) -> np.ndarray:
        """Noisy points in the sensor frame (fixed sensors)."""
        return self._sensors[name].capture(self._scene, self._true_pose[name], **kw)

    # ---- mobile sensors -------------------------------------------------------------------
    def install_mobile(self, name: str, cfg_id: str):
        self._sensors[name] = make_sensor(self.sensor_cfgs[cfg_id], rng=self._rng)

    def capture_mobile(self, name: str, true_world_T_sensor: np.ndarray, **kw) -> np.ndarray:
        """The robot layer (sim/robots.py) owns the true pose; the pipeline only ever sees the
        points (sensor frame) and its own pose estimate."""
        self._true_pose[name] = true_world_T_sensor
        return self._sensors[name].capture(self._scene, true_world_T_sensor, **kw)

    @property
    def collision_meshes(self):
        """For the simulator's collision checker only (sim/robots.py)."""
        return self._scene.hangar, self._scene.object
