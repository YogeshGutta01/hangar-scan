"""Hangar Scan Challenge - single entry point.

    python run.py --object path/to/object.stl --out scan.ply

The pipeline (pipeline/) only ever reads assets/hangar.stl.
The object STL is passed ONLY to sim/truth/ (the simulated sensors and collision checks)
and eval/ (self-scoring).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
HANGAR_STL = ROOT / "assets" / "hangar.stl"
MAX_SENSORS = 20


def load_config():
    sensors = yaml.safe_load((ROOT / "config" / "sensors.yaml").read_text())["sensors"]
    robots = yaml.safe_load((ROOT / "config" / "robots.yaml").read_text())["robots"]
    total = sum(int(s.get("count", 1)) for s in sensors)
    if total > MAX_SENSORS:
        sys.exit(f"Sensor budget exceeded: {total} > {MAX_SENSORS}")
    return sensors, robots, total


def run(object_stl: Path, out: Path, run_dir: Path, seed: int = 0, verbose=True):
    from pipeline.execute import scan_with_ground_unit
    from pipeline.map import HangarMap
    from pipeline.plan_basic import shell_views
    from pipeline.search import find_object, overview_lidar_poses
    from pipeline.stitch_basic import stitch
    from sim.clock import RunLog
    from sim.io import write_ply
    from sim.robots import GroundUnit
    from sim.world import World

    sensors, robots, _ = load_config()
    cfgs = {s["id"]: s for s in sensors}
    run_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(run_dir / "run_log.jsonl")
    log.event("start", object=str(object_stl), seed=seed)
    say = print if verbose else (lambda *a, **k: None)

    # --- simulator side: build the world (the only place the object STL is opened) --------
    world = World(HANGAR_STL, object_stl, cfgs, seed=seed)
    for n, T in overview_lidar_poses().items():
        world.install_fixed(n, "overview_lidar", T)
    unit = GroundUnit("ground_1", world, robots, log=log, seed=seed + 1)

    # --- pipeline side: only sensor data + hangar map from here on ------------------------
    hmap = HangarMap(HANGAR_STL)
    t0 = time.perf_counter()
    model, _ = find_object(world, hmap)
    if model is None:
        say("search: nothing found by the overview lidars (small object) - floor patrol comes in Step 6")
        write_ply(__import__("numpy").zeros((0, 3)), out)
        log.event("end", result="not_found")
        return {"found": False}
    say(f"search: {model.summary()}")
    unit.agent.t = 10.0  # the 10 s lidar search happens first

    views = shell_views(model)
    captures, skipped = scan_with_ground_unit(unit, views, model, hmap)
    say(f"scan:   {len(captures)} captures of {len(views)} planned views "
        f"(skipped: {skipped['reach']} out of reach, {skipped['planner_unsafe']} too close, "
        f"{skipped['collision']} COLLISIONS); "
        f"simulated time {unit.agent.t / 60:.1f} min, battery {100 * unit.agent.battery.level:.0f}%")
    cloud = stitch(captures, hmap)
    write_ply(cloud, out)
    say(f"output: {len(cloud):,} points -> {out}  ({time.perf_counter() - t0:.1f} s compute)")
    log.event("end", result="ok", points=len(cloud), sim_time_s=unit.agent.t, captures=len(captures))
    return {"found": True, "captures": len(captures), "sim_time_s": unit.agent.t, "points": len(cloud)}


def main():
    p = argparse.ArgumentParser(description="Autonomous hangar scan: STL in, stitched PLY out.")
    p.add_argument("--object", type=Path, help="object STL (given to the simulator only)")
    p.add_argument("--out", type=Path, default=Path("scan.ply"), help="output point cloud (.ply)")
    p.add_argument("--run-dir", type=Path, default=Path("runs") / time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--check", action="store_true", help="only validate config and hangar map")
    args = p.parse_args()

    sensors, robots, total = load_config()
    print(f"Config OK: {len(sensors)} sensor types, {total}/{MAX_SENSORS} sensors, {len(robots)} robot types")
    import trimesh
    hangar = trimesh.load(HANGAR_STL)
    print(f"Hangar OK: {len(hangar.faces)} triangles, watertight={hangar.is_watertight}, "
          f"bounds={hangar.bounds.round(2).tolist()}")
    if args.check:
        return
    if args.object is None:
        p.error("--object is required unless --check is given")
    result = run(args.object, args.out, args.run_dir, args.seed)
    (args.run_dir / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
