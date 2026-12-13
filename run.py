"""Hangar Scan Challenge - single entry point.

    python run.py --object path/to/object.stl --out scan.ply

The pipeline (pipeline/) only ever reads assets/hangar.stl.
The object STL is passed ONLY to sim/truth/ (the simulated sensors and collision checks)
and eval/ (self-scoring).
"""
import os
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


def _roi_points(caps, roi, per_scan=400_000, rays=False):
    """World points inside the region of interest, a random subset per scan. With rays=True,
    a list of (scanner origin, points) for free-space carving."""
    import numpy as np
    rng = np.random.default_rng(0)
    out = []
    for p, T, _ in caps:
        p = np.asarray(p)
        if len(p) > 4 * per_scan:
            p = p[rng.integers(0, len(p), 4 * per_scan)]
        w = p @ T[:3, :3].T + T[:3, 3]
        w = w[np.all((w >= roi[0]) & (w <= roi[1]), axis=1)][:per_scan]
        out.append((T[:3, 3].copy(), w) if rays else w)
    if rays:
        return out
    return np.vstack(out) if out else np.zeros((0, 3))


def run(object_stl: Path, out: Path, run_dir: Path, seed: int = 0, verbose=True, hooks=None, ground_units: int = 2):
    """hooks (optional, for viewers): dict with any of
    on_patrol(unit_index, xy, yaw, t, new_points), on_found(model), on_plan(round, stations),
    on_ground(unit_name, points_cam, est_T, xy, yaw, t), on_crane(points_cam, est_T, xyz, t),
    on_phase(name, label), on_log(run_log) (see web/replay.py)."""
    import numpy as np

    from pipeline.execute_tls import FloorGrid, scan_crane, scan_floor
    from pipeline.map import HangarMap
    from pipeline.patrol import patrol
    from pipeline.plan_crane import crane_views
    from pipeline.plan_tls import StationPlanner, order_route, split_floor
    from pipeline.register_tls import register_to_hangar
    from pipeline.search import find_object, overview_lidar_poses
    import shutil
    from pipeline import stitch_basic
    from pipeline.stitch_basic import stitch
    from sim.clock import RunLog
    from sim.crane import CraneHead
    from sim.io import write_ply
    from sim.robots import GroundUnit, check_units_clear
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
    units = [GroundUnit(f"ground_{i + 1}", world, robots, log=log, seed=seed + 1 + i) for i in range(ground_units)]
    for u, xy in zip(units, ([-38.0, -34.5], [38.0, 34.5])):     # staging corners
        u.base_xy = np.array(xy)
    for u in units:
        u.others = [o for o in units if o is not u]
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
        who = "both ground units" if len(units) == 2 else "the ground unit"
        say(f"search: overview lidars see nothing -> floor patrol with {who}")
        phase("patrol", f"Search: floor patrol with {who}")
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

    phase("plan", "Planning laser-scanner stations from the coarse model")
    roi = (model.aabb_min - 0.5, model.aabb_max + 0.5)
    roi[0][2] = max(roi[0][2], 0.0)
    use_crane = model.aabb_max[2] > units[0].scanner_z_range[1] - 0.3   # ground scanners can't see the top
    planner = StationPlanner(model, hmap, units[0], crane if use_crane else None, n_ground=len(units))
    grid = FloorGrid(hmap, planner.obstacles, units[0], known=lambda xy, top: planner.column_known(xy, top, 0.3))
    planner.reach = (grid, grid.reachable([u.base_xy for u in units]))
    stations, pinfo = planner.plan()
    floor = [s for s in stations if s[0] == "floor"]
    crane_st = [s for s in stations if s[0] == "crane"]
    split = split_floor(floor, [u.base_xy for u in units])
    split = [[s[i] for i in order_route(u.base_xy, [p for _, p, *_ in s])] for u, s in zip(units, split)]
    crane_st = [crane_st[i] for i in order_route(crane.pos[:2], [p for _, p, *_ in crane_st])]
    travel_z = crane_views(model, crane)[1] if crane_st else None
    say(f"plan:   {len(floor)} floor + {len(crane_st)} crane scanner stations from {pinfo['candidates']} "
        f"candidates; they see {100 * pinfo['seen']:.0f}% of {pinfo['targets']} surface targets "
        f"({100 * pinfo['coverable']:.0f}% seeable from any candidate)")

    if hooks.get("on_plan"):
        hooks["on_plan"](1, [(u.name, p, r) for u, st in zip(units, split) for _, p, _, r in st] +
                         [("crane", p, r) for _, p, _, r in crane_st])
    phase("scan", ("Scanning: two ground units + crane head (Leica RTC360)" if len(units) == 2
                   else "Scanning: one ground unit + crane head (Leica RTC360)"))
    caps, stats = [], {}
    hook = hooks.get("on_ground")
    for u, st in zip(units, split):
        c, sk = scan_floor(u, st, grid, roi, on_capture=(lambda *a, _n=u.name, **k: hook(_n, *a, **k)) if hook else None,
                           on_move=hooks.get("on_move"))
        caps += c
        stats[u.name] = (len(c), len(st), sk)

    # Phase 2: the coarse model never saw under the aircraft. Register the ground scans so
    # far to the hangar, add their points to the planner, and send the units to the
    # stations that are now known to be clear, for the surface nobody has scanned yet.
    ground_caps, rs1 = register_to_hangar(caps, hmap, roi)
    seen = _roi_points(ground_caps, roi)
    carved = planner.carve(_roi_points(ground_caps, roi, per_scan=200_000, rays=True))
    left = planner.update(seen)
    g_reach = FloorGrid(hmap, planner.obstacles, units[0], known=lambda xy, top: planner.column_known(xy, top, 0.3))
    planner.reach = (g_reach, g_reach.reachable([u.base_xy for u in units]))
    # round 2 gets at most ~6 min of extra work per ground unit (time is scored too)
    st2, pinfo2 = planner.plan(only="floor", budget_s=len(units) * 360.0)
    if not st2:
        say(f"plan 2: no further reachable station ({carved:,} voxels carved free by the first scans)")
    if st2:
        split2 = split_floor(st2, [u.base_xy for u in units])
        grid2 = g_reach
        say(f"plan 2: {len(st2)} more floor stations for the {left} targets still unscanned "
            f"({carved:,} voxels carved free by the first scans)")
        if hooks.get("on_plan"):
            hooks["on_plan"](2, [(u.name, p, r) for u, st in zip(units, split2) for _, p, _, r in st])
        for u, st in zip(units, split2):
            st = [st[i] for i in order_route(u.base_xy, [p for _, p, *_ in st])]
            c, sk = scan_floor(u, st, grid2, roi, on_capture=(lambda *a, _n=u.name, **k: hook(_n, *a, **k)) if hook else None,
                               on_move=hooks.get("on_move"))
            caps += c
            n0, p0, sk0 = stats[u.name]
            stats[u.name] = (n0 + len(c), p0 + len(st), {k: sk0[k] + sk[k] for k in sk0})
    c, sk = scan_crane(crane, crane_st, travel_z, roi, on_capture=hooks.get("on_crane"))
    caps += c
    stats["crane"] = (len(c), len(crane_st), sk)
    for name, (n, planned, sk) in stats.items():
        say(f"scan:   {name}: {n} scans of {planned} planned; skipped {sk}")
    t_end = max(a.agent.t for a in units + [crane])
    unit_hits = check_units_clear(units, log)      # simulator: ground unit vs ground unit (rule 17)
    ncol = sum(sk.get("collision", 0) for _, _, sk in stats.values()) + patrol_collisions + len(unit_hits)
    say(f"time:   {t_end / 60:.1f} min simulated (ground {' / '.join(f'{u.agent.t / 60:.1f}' for u in units)}, "
        f"crane {crane.agent.t / 60:.1f}); collisions {ncol}")

    phase("register", "Registering scans to the hangar and to each other (ICP)")
    n1 = len(ground_caps)                          # phase-1 ground scans are already aligned
    rest, rstats = register_to_hangar(caps[n1:], hmap, roi)
    caps = ground_caps + rest
    rstats["aligned"] += rs1["aligned"]
    rstats["rejected"] += rs1["rejected"]
    # (refine_on_object, scan-to-scan ICP on the object, was tested and made poses worse than
    # the hangar alignment alone in simulation (0.24 -> 0.5 mm mean error), so it is off.)
    say(f"poses:  {rstats['aligned']} scans aligned to the hangar (median fit {rstats['rms_mm']:.1f} mm), "
        f"{rstats['rejected']} kept at odometry")
    phase("merge", "Merging and writing the PLY")
    npts = stitch(caps, hmap, out, roi=roi)
    shutil.rmtree(stitch_basic.SPILL_DIR, ignore_errors=True)
    say(f"output: {npts:,} points -> {out}  ({time.perf_counter() - t0:.1f} s compute)")
    log.event("end", result="ok", points=npts, sim_time_s=t_end, captures=len(caps))
    return {"found": True, "captures": len(caps), "sim_time_s": t_end, "points": npts,
            "crane_scans": stats["crane"][0], "collisions": ncol, "found_by": how,
            "hangar_aligned": rstats["aligned"], "planned_target_coverage": round(pinfo["seen"], 3)}


def main():
    p = argparse.ArgumentParser(description="Autonomous hangar scan: STL in, stitched PLY out.")
    p.add_argument("--object", type=Path, help="object STL (given to the simulator only)")
    p.add_argument("--out", type=Path, default=Path("scan.ply"), help="output point cloud (.ply)")
    p.add_argument("--run-dir", type=Path, default=Path("runs") / time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ground-units", type=int, default=2, choices=(1, 2),
                   help="ground units with a scanner (2 = 3-scanner design, 1 = 2-scanner design)")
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
    result = run(args.object, args.out, args.run_dir, args.seed, hooks=hooks, ground_units=args.ground_units)
    (args.run_dir / "result.json").write_text(json.dumps(result, indent=2))
    if rec:
        rec.close(result)


if __name__ == "__main__":
    main()
