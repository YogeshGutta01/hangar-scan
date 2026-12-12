"""Hangar Scan Challenge - single entry point.

    python run.py --object path/to/object.stl --out scan.ply

The pipeline (pipeline/) only ever reads assets/hangar.stl.
The object STL is passed ONLY to sim/truth/ (the simulated sensors) and eval/ (self-scoring).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
HANGAR_STL = ROOT / "assets" / "hangar.stl"
MAX_SENSORS = 20


def load_config():
    sensors = yaml.safe_load((ROOT / "config" / "sensors.yaml").read_text())["sensors"]
    robots = yaml.safe_load((ROOT / "config" / "robots.yaml").read_text())["robots"]
    total = sum(int(s.get("count", 1)) for s in sensors)
    if total > MAX_SENSORS:
        sys.exit(f"Sensor budget exceeded: {total} > {MAX_SENSORS}")
    return sensors, robots, total


def main():
    p = argparse.ArgumentParser(description="Autonomous hangar scan: STL in, stitched PLY out.")
    p.add_argument("--object", type=Path, help="object STL (given to the simulator only)")
    p.add_argument("--out", type=Path, default=Path("scan.ply"), help="output point cloud (.ply)")
    p.add_argument("--run-dir", type=Path, default=Path("runs") / time.strftime("%Y%m%d-%H%M%S"))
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

    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "run_log.jsonl").write_text(json.dumps({"event": "start", "object": str(args.object)}) + "\n")
    # Steps 2-7 plug in here:
    #   sim = sim.world.World(HANGAR_STL, args.object, sensors, robots)   # Step 2
    #   box, coarse = pipeline.search.find_object(sim, HANGAR_STL)        # Step 3
    #   captures = pipeline.execute.scan(sim, coarse)                     # Steps 4 and 6
    #   cloud = pipeline.register.stitch(captures, HANGAR_STL)            # Step 7
    #   pipeline.io.write_ply(cloud, args.out)
    raise NotImplementedError("Pipeline not built yet - continue with Step 2 of the build guide.")


if __name__ == "__main__":
    main()
