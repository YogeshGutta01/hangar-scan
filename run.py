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


def run(object_stl: Path, out: Path, run_dir: Path, seed: int = 0, verbose=True, hooks=None):
    """hooks (optional, for viewers): dict with any of
    on_patrol(unit_index, xy, yaw, t, new_points), on_found(model), on_trackers(spots_xy),
    on_ground(unit_name, points_cam, est_T, xy, yaw, t), on_crane(points_cam, est_T, xyz, t),
    on_phase(name, label), on_log(run_log) (see web/replay.py)."""
    import numpy as np

    from pipeline.execute import scan_with_crane, scan_with_ground_unit, split_views
    from pipeline.map import HangarMap
    from pipeline.patrol import patrol
    from pipeline.plan_basic import shell_views
    from pipeline.plan_crane import crane_views
    from pipeline.plan_surface import surface_views
    from pipeline.register import refine, refine_scale
    from pipeline.trackers import choose_spots
    from pipeline.search import find_object, overview_lidar_poses
    import shutil
    from pipeline import stitch_basic
    from pipeline.stitch_basic import stitch
    from sim.clock import RunLog
    from sim.crane import CraneHead
    from sim.io import write_ply
    from sim.robots import GroundUnit
    from sim.world import World

    hooks = hooks or {}
    sensors, robots, _ = load_config()
    cfgs = {s["id"]: s for s in sensors}
    run_dir.mkdir(parents=True, exist_ok=True)
    stitch_basic.SPILL_DIR = run_dir / "caps"      # captures live on disk (an aircraft has thousands)
    log = RunLog(run_dir / "run_log.jsonl")
    log.event("start", object=str(object_stl), seed=seed)
    say = print if verbose else (lambda *a, **k: None)
    phase = hooks.get("on_phase") or (lambda *a: None)
    if hooks.get("on_log"):
        hooks["on_log"](log)

    # --- simulator side: build the world (the only place the object STL is opened) --------
    world = World(HANGAR_STL, object_stl, cfgs, seed=seed)
    for n, T in overview_lidar_poses().items():
        world.install_fixed(n, "overview_lidar", T)
    units = [GroundUnit(f"ground_{i + 1}", world, robots, log=log, seed=seed + 1 + i) for i in range(2)]
    units[0].base_xy, units[1].base_xy = np.array([-38.0, -34.5]), np.array([38.0, 34.5])  # staging corners
    crane = CraneHead(world, robots, log=log, seed=seed + 7, start=robots["crane_head"]["park_xyz_m"])

    # --- pipeline side: only sensor data + hangar map from here on ------------------------
    hmap = HangarMap(HANGAR_STL)
    t0 = time.perf_counter()
    SEARCH_S = 10.0
    phase("search", "Search: overview lidars")
    model, _ = find_object(world, hmap, seconds=SEARCH_S)
    for a in units + [crane]:
        a.agent.t = SEARCH_S
    how = "overview lidars"
    patrol_collisions = 0
    if model is None:
        say("search: overview lidars see nothing -> floor patrol with both ground units")
        phase("patrol", "Search: floor patrol with both ground units")
        model, info = patrol(units, hmap, on_step=hooks.get("on_patrol"))
        how = f"floor patrol ({info['frames']} depth frames)"
        patrol_collisions = info["collisions"]
        if model is None:
            write_ply(np.zeros((0, 3)), out)
            log.event("end", result="not_found", sim_time_s=info["t"])
            say(f"search: nothing found after a full floor patrol ({info['t'] / 60:.1f} min)")
            return {"found": False, "sim_time_s": info["t"], "collisions": patrol_collisions}
        t_found = info["t"]
        for a in units + [crane]:
            a.agent.t = max(a.agent.t, t_found)
    say(f"search: found by {how} at {units[0].agent.t / 60:.1f} min: {model.summary()}")
    if hooks.get("on_found"):
        hooks["on_found"](model)

    phase("plan", "Planning views from the coarse model")
    # ground units: side and low views, split between the two units
    big = np.linalg.norm(model.aabb_max[:2] - model.aabb_min[:2]) > 8.0
    # small objects: shell rings around the box PLUS surface-driven views, which add the
    # back sides the lidars never saw (e.g. the underside of a plate)
    views_a, views_b = split_views(surface_views(model) if big else shell_views(model) + surface_views(model), model)
    # crane: top-down views. Skipped when the arms can already look down on the top (low
    # objects): lowering the head from 17 m takes minutes.
    GROUND_MAX_CAM_Z = 2.6
    if model.aabb_max[2] + 1.0 <= GROUND_MAX_CAM_Z:
        stations, travel_z = np.zeros((0, 3)), None
    else:
        stations, travel_z = crane_views(model, crane)

    # laser trackers: pick 3 spots that see the planned cameras; the AMRs set the stands
    # down, then each tracker references itself to the hangar's wall nests
    cam_xyz = [T[:3, 3] for T in views_a + views_b] + [tuple(p) for p in stations]
    base_xy = [units[0].base_for(T)[0] for T in views_a + views_b]
    spots, tcov = choose_spots(model, hmap, cam_xyz, base_xy)
    world.install_trackers(spots)
    if hooks.get("on_trackers"):
        hooks["on_trackers"](spots)
    phase("trackers", "Setting down and referencing laser trackers")
    order = sorted(range(len(spots)), key=lambda k: np.linalg.norm(spots[k] - units[0].base_xy))
    for k, j in enumerate(order):
        u = units[0] if k < 2 else units[1]
        u.drive_to(spots[j], 0.0)
        u.agent.spend(60.0, "set_down_tracker", spot=np.round(spots[j], 2).tolist())
    t_ready = max(a.agent.t for a in units + [crane]) + 120.0     # referencing to wall nests
    for a in units + [crane]:
        a.agent.t = t_ready
    say(f"trackers: {len(spots)} set down at {np.round(spots, 1).tolist()}; they see "
        f"{100 * tcov:.0f}% of the planned camera positions; ready at {t_ready / 60:.1f} min")

    phase("scan", "Scanning: two ground units + crane head")
    caps, stats = [], {}
    for u, v in zip(units, (views_a, views_b)):
        hook = hooks.get("on_ground")
        c, sk = scan_with_ground_unit(u, v, model, hmap,
                                      on_capture=(lambda *a, _n=u.name: hook(_n, *a)) if hook else None)
        caps += c
        stats[u.name] = (len(c), len(v), sk)
    # crane, in parallel with the ground units
    c, sk = scan_with_crane(crane, stations, travel_z, model, hmap, on_capture=hooks.get("on_crane"))
    caps += c
    stats["crane"] = (len(c), len(stations), sk)
    for name, (n, planned, sk) in stats.items():
        say(f"scan:   {name}: {n} captures of {planned} planned; skipped {sk}")
    t_end = max(a.agent.t for a in units + [crane])
    ncol = sum(sk.get("collision", 0) for _, _, sk in stats.values()) + patrol_collisions
    say(f"time:   {t_end / 60:.1f} min simulated (ground {units[0].agent.t / 60:.1f} / "
        f"{units[1].agent.t / 60:.1f}, crane {crane.agent.t / 60:.1f}); collisions {ncol}")

    srcs = {}
    for _, _, src in caps:
        k = "tracker" if src.startswith("tracker") else src
        srcs[k] = srcs.get(k, 0) + 1
    phase("register", "Registering captures (ICP)")
    caps, rstats = refine(caps)
    if len(caps) <= 600:                     # per-capture scale fit (too slow for an aircraft yet)
        caps = refine_scale(caps)
    say(f"poses:  {srcs}; ICP on the rest: {rstats['icp_ok']} aligned, {rstats['icp_rejected']} kept at odometry")
    phase("merge", "Merging and writing the PLY")
    npts = stitch(caps, hmap, out)
    shutil.rmtree(stitch_basic.SPILL_DIR, ignore_errors=True)
    say(f"output: {npts:,} points -> {out}  ({time.perf_counter() - t0:.1f} s compute)")
    log.event("end", result="ok", points=npts, sim_time_s=t_end, captures=len(caps))
    return {"found": True, "captures": len(caps), "sim_time_s": t_end, "points": npts,
            "crane_captures": stats["crane"][0], "collisions": ncol, "found_by": how,
            "tracker_posed": srcs.get("tracker", 0), "tracker_view_coverage": round(tcov, 3)}


def main():
    p = argparse.ArgumentParser(description="Autonomous hangar scan: STL in, stitched PLY out.")
    p.add_argument("--object", type=Path, help="object STL (given to the simulator only)")
    p.add_argument("--out", type=Path, default=Path("scan.ply"), help="output point cloud (.ply)")
    p.add_argument("--run-dir", type=Path, default=Path("runs") / time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--check", action="store_true", help="only validate config and hangar map")
    p.add_argument("--replay", action="store_true", help="also write run-dir/replay.jsonl for the web viewer")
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
    rec = None
    if args.replay:
        from web.replay import Recorder
        rec = Recorder(args.run_dir / "replay.jsonl", seed=args.seed)
    hooks = {**rec.hooks(), "on_log": rec.attach_log} if rec else None
    result = run(args.object, args.out, args.run_dir, args.seed, hooks=hooks)
    (args.run_dir / "result.json").write_text(json.dumps(result, indent=2))
    if rec:
        rec.close(result)


if __name__ == "__main__":
    main()
