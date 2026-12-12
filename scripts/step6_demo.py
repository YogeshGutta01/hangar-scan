"""Step 6-7 check: floor patrol, two ground units in parallel, crane sensor head, laser-tracker poses.

    python scripts/step6_demo.py

Runs the cases that were weakest in the Step 5 batch and prints how they score now.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.score import load_ply, score  # noqa: E402
from eval.test_objects import make  # noqa: E402
from run import run  # noqa: E402

# (object, seed, near wall, Step 5 result for the same object: cov@100mm, sim minutes)
CASES = [("bracket", 0, False, "never found"),
         ("tilted_plate", 12, True, "40.7%, 16 min"),
         ("tilted_plate", 3, False, "avg 55.7%, 16 min"),
         ("cavity_box", 2, False, "avg 59.2%, 10 min"),
         ("pipe", 4, False, "avg 95.6%, 5.5 min")]

out = ROOT / "runs" / "step6"
rows = []
for name, seed, wall, before in CASES:
    stl = make(name, out / "objects", seed=seed, near_wall=wall)
    ply = out / f"{name}_{seed}.ply"
    label = f"{name} {seed}{' (wall)' if wall else ''}"
    print(f"=== {label}")
    res = run(stl, ply, out / f"{name}_{seed}", seed=seed)
    if res["found"]:
        s = score(stl, load_ply(ply))
        now = f"{100 * s['coverage_100mm']:.1f}% @100mm, {100 * s['coverage_3mm']:.1f}% @3mm, {res['sim_time_s'] / 60:.1f} min"
    else:
        now = "not found"
    rows.append((label, before, now, res.get("collisions", 0)))
    print()

print(f"{'case':24s} {'Step 5':20s} {'now':40s} collisions")
for r in rows:
    print(f"{r[0]:24s} {r[1]:20s} {r[2]:40s} {r[3]}")
