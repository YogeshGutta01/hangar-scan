"""Step 3 check: find unknown objects with the 4 overview lidars.

    python scripts/step3_demo.py [seconds]   (default 10 s of lidar data)

For each test object at a random pose: run the search (pipeline sees only lidar points),
then compare the found box with the true bounds (truth is used ONLY for this report).
Done when every box contains its object and lies within 0.5 m of it, and objects too small
for the lidars (< 0.5 m) are reported as not found instead of producing a false box.
"""
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.test_objects import OBJECTS, make  # noqa: E402
from pipeline.map import HangarMap  # noqa: E402
from pipeline.search import find_object, overview_lidar_poses  # noqa: E402
from sim.io import write_ply  # noqa: E402
from sim.world import World  # noqa: E402

seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
cfgs = {s["id"]: s for s in yaml.safe_load((ROOT / "config/sensors.yaml").read_text())["sensors"]}
hmap = HangarMap(ROOT / "assets/hangar.stl")
out = ROOT / "runs" / "step3"
cases = [(n, i + 1, False) for i, n in enumerate(OBJECTS)] + [("cavity_box", 2, True)]
all_ok = True
cases.append(("b787_10", 0, False))  # GMR's sample object (eval/reference)
for name, seed, near_wall in cases:
    stl = (ROOT / "eval/reference/b787_10.stl" if name == "b787_10"
           else make(name, out / "objects", seed=seed, near_wall=near_wall))
    world = World(ROOT / "assets/hangar.stl", stl, cfgs, seed=seed)
    for n, T in overview_lidar_poses().items():
        world.install_fixed(n, "overview_lidar", T)
    t0 = time.perf_counter()
    model, _ = find_object(world, hmap, seconds=seconds)
    dt = time.perf_counter() - t0
    truth = trimesh.load(stl).bounds  # report only
    label = f"{name}{' (near wall)' if near_wall else ''}"
    if model is None:
        small = np.max(truth[1] - truth[0]) < 0.5
        print(f"[{label:24s}] {'OK ' if small else 'BAD'} not seen by lidar in {seconds:.0f} s "
              f"(object is {np.round(truth[1] - truth[0], 2).tolist()} m) -> ground patrol in Step 6")
        all_ok &= bool(small)
        continue
    contains = np.all(model.aabb_min - 0.5 <= truth[0]) and np.all(model.aabb_max + 0.5 >= truth[1])
    err = np.max(np.abs(np.concatenate([model.aabb_min - truth[0], model.aabb_max - truth[1]])))
    all_ok &= bool(contains)
    print(f"[{label:24s}] {'OK ' if contains else 'BAD'} box error <= {err:.2f} m, "
          f"{len(model.points)} pts, {dt:.1f} s compute"
          + ("  -> needs close inspection" if model.needs_inspection else ""))
    print(f"    {model.summary()}")
    write_ply(model.points, out / f"{name}_{seed}_found.ply")
print("\nDONE WHEN: all boxes OK ->", "PASS" if all_ok else "not yet")
