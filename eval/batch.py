"""Step 5: overnight batch. Every test object at many random poses, scored.

    caffeinate -i python eval/batch.py            # macOS: keeps the Mac awake
    python eval/batch.py --seeds 10 --summary     # just print the summary table

Writes one row per run to eval/results.csv. Already-finished (object, seed) rows are skipped,
so you can stop it (Ctrl+C) and start it again at any time.
"""
import argparse
import csv
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.score import load_ply, score  # noqa: E402
from eval.test_objects import OBJECTS, make  # noqa: E402

CSV = ROOT / "eval" / "results.csv"
FIELDS = ["object", "seed", "near_wall", "found", "captures", "sim_time_min", "points",
          "coverage_3mm", "coverage_100mm", "rms_mm", "compute_s", "error"]


def done_keys():
    if not CSV.exists():
        return set()
    with CSV.open() as f:
        return {(r["object"], r["seed"]) for r in csv.DictReader(f)}


def run_one(name, seed, near_wall, work):
    from run import run
    stl = make(name, work / "objects", seed=seed, near_wall=near_wall)
    ply = work / f"{name}_{seed}.ply"
    t0 = time.perf_counter()
    res = run(stl, ply, work / f"{name}_{seed}", seed=seed, verbose=False)
    row = {"object": name, "seed": seed, "near_wall": near_wall, "found": res["found"],
           "captures": res.get("captures", 0), "sim_time_min": round(res.get("sim_time_s", 0) / 60, 1),
           "points": res.get("points", 0), "error": ""}
    if res["found"]:
        s = score(stl, load_ply(ply))
        row.update(coverage_3mm=round(s["coverage_3mm"], 4), coverage_100mm=round(s["coverage_100mm"], 4),
                   rms_mm=round(s["rms_mm"], 2))
    else:
        row.update(coverage_3mm=0, coverage_100mm=0, rms_mm="")
    row["compute_s"] = round(time.perf_counter() - t0, 1)
    ply.unlink(missing_ok=True)  # keep the disk small overnight
    return row


def summary():
    if not CSV.exists():
        print("no results yet")
        return
    rows = list(csv.DictReader(CSV.open()))
    print(f"\n{len(rows)} runs in {CSV}\n")
    print(f"{'object':14s} {'runs':>4s} {'found':>6s} {'cov@3mm':>8s} {'cov@100mm':>10s} {'RMS mm':>7s} "
          f"{'sim min':>8s} {'errors':>6s}")
    for name in sorted({r["object"] for r in rows}):
        rs = [r for r in rows if r["object"] == name]
        ok = [r for r in rs if r["found"] == "True"]
        f = lambda k: np.mean([float(r[k]) for r in ok]) if ok else float("nan")  # noqa: E731
        print(f"{name:14s} {len(rs):4d} {len(ok):6d} {100 * f('coverage_3mm'):7.1f}% {100 * f('coverage_100mm'):9.1f}% "
              f"{f('rms_mm'):7.2f} {f('sim_time_min'):8.1f} {sum(1 for r in rs if r['error']):6d}")
    worst = sorted([r for r in rows if r["found"] == "True"], key=lambda r: float(r["coverage_100mm"]))[:3]
    if worst:
        print("\nworst runs (by 100 mm coverage) - look at these first:")
        for r in worst:
            print(f"  {r['object']} seed {r['seed']}{' near wall' if r['near_wall'] == 'True' else ''}: "
                  f"{100 * float(r['coverage_100mm']):.1f}% @100mm, {r['captures']} captures")
    errs = [r for r in rows if r["error"]]
    if errs:
        print("\nerrors:")
        for r in errs[:5]:
            print(f"  {r['object']} seed {r['seed']}: {r['error'][:200]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10, help="random poses per object")
    ap.add_argument("--summary", action="store_true", help="only print the summary")
    args = ap.parse_args()
    if args.summary:
        return summary()
    work = ROOT / "runs" / "batch"
    have = done_keys()
    jobs = [(n, s, s % 3 == 0) for n in OBJECTS for s in range(1, args.seeds + 1)]  # every 3rd near a wall
    todo = [j for j in jobs if (j[0], str(j[1])) not in have]
    print(f"{len(jobs)} runs planned, {len(jobs) - len(todo)} already done, {len(todo)} to go")
    new_file = not CSV.exists()
    with CSV.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for i, (name, seed, near_wall) in enumerate(todo, 1):
            try:
                row = run_one(name, seed, near_wall, work)
            except Exception as e:  # keep going overnight, record the failure
                row = {"object": name, "seed": seed, "near_wall": near_wall, "found": False,
                       "error": f"{type(e).__name__}: {e} | {traceback.format_exc(limit=2)!r}"}
            w.writerow(row)
            f.flush()
            print(f"[{i}/{len(todo)}] {name} seed {seed}: found={row['found']} "
                  f"cov@3mm={row.get('coverage_3mm', '')} cov@100mm={row.get('coverage_100mm', '')} "
                  f"{row.get('compute_s', '')} s {'ERROR ' + row['error'][:80] if row.get('error') else ''}",
                  flush=True)
    summary()


if __name__ == "__main__":
    main()
