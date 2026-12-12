"""Replay recorder: writes replay.jsonl, one JSON event per line, as the run goes.

The web viewer plays this file back (finished runs) or tails it (live runs). Points are
what the pipeline itself measured, placed with the pipeline's own pose estimate, thinned
for the browser. Nothing here reads the object STL.

Event kinds (all carry "t", simulated seconds, except "phase" and "result"):
  phase    {name, label}                    pipeline stage changed
  patrol   {agent, xy, yaw, pts}            one floor-patrol step (pts: change hits)
  found    {min, max}                       coarse bounding box of the object
  trackers {xy}                             laser tracker spots (stands at 1.6 m)
  capture  {agent, kind, base, cam, pts}    one area-camera capture
  collision{agent, body, with, point}       logged contact (should never happen)
  result   {...}                            final summary from run()
"""
import json
import time
from pathlib import Path

import numpy as np

PTS_PER_CAPTURE = 1200
PTS_PER_PATROL = 80


def _pts(p, n, rng):
    p = np.asarray(p, float).reshape(-1, 3)
    if len(p) > n:
        p = p[rng.choice(len(p), n, replace=False)]
    return np.round(p * 1000).astype(int).ravel().tolist()      # mm, flat [x,y,z,x,y,z,...]


def _world(T, p):
    p = np.asarray(p, float).reshape(-1, 3)
    return p @ T[:3, :3].T + T[:3, 3]


class Recorder:
    def __init__(self, path: Path, seed: int = 0):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w")
        self.rng = np.random.default_rng(seed)
        self.t_last = 0.0
        self.write("phase", name="start", label="Starting", wall=time.time())

    def write(self, _event, **f):
        self._f.write(json.dumps({"e": _event, **f}, separators=(",", ":")) + "\n")
        self._f.flush()

    def _t(self, t):
        self.t_last = max(self.t_last, float(t))
        return round(float(t), 2)

    # --- hooks for run() ------------------------------------------------------------
    def phase(self, name, label):
        self.write("phase", name=name, label=label, t=round(self.t_last, 2))

    def on_patrol(self, i, xy, yaw, t, new):
        self.write("patrol", t=self._t(t), agent=f"ground_{i + 1}", xy=np.round(xy, 3).tolist(),
                   yaw=round(float(yaw), 4), pts=_pts(new, PTS_PER_PATROL, self.rng) if len(new) else [])

    def on_found(self, model):
        self.write("found", t=round(self.t_last, 2), min=np.round(model.aabb_min, 3).tolist(),
                   max=np.round(model.aabb_max, 3).tolist())

    def on_trackers(self, spots):
        self.write("trackers", t=round(self.t_last, 2), xy=np.round(np.asarray(spots), 3).tolist())

    def on_ground(self, name, pts_cam, est_T, xy, yaw, t):
        self.write("capture", t=self._t(t), agent=name, kind="ground",
                   base=[round(float(xy[0]), 3), round(float(xy[1]), 3), round(float(yaw), 4)],
                   cam=np.round(est_T[:3, :4], 4).ravel().tolist(),
                   pts=_pts(_world(est_T, pts_cam), PTS_PER_CAPTURE, self.rng))

    def on_crane(self, pts_cam, est_T, xyz, t):
        self.write("capture", t=self._t(t), agent="crane", kind="crane",
                   base=np.round(np.asarray(xyz, float), 3).tolist(),
                   cam=np.round(est_T[:3, :4], 4).ravel().tolist(),
                   pts=_pts(_world(est_T, pts_cam), PTS_PER_CAPTURE, self.rng))

    def hooks(self):
        return {"on_patrol": self.on_patrol, "on_found": self.on_found, "on_trackers": self.on_trackers,
                "on_ground": self.on_ground, "on_crane": self.on_crane, "on_phase": self.phase}

    def attach_log(self, log):
        """Copy collision events from the run log into the replay."""
        orig = log.event

        def event(kind, **f):
            orig(kind, **f)
            if kind == "collision":
                self.write("collision", **{k: v for k, v in f.items() if k in ("t", "agent", "body", "with", "point")})
        log.event = event

    def close(self, result):
        self.write("result", **result)
        self.write("phase", name="done", label="Done", t=round(self.t_last, 2), wall=time.time())
        self._f.close()
