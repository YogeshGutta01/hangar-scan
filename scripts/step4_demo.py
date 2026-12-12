"""Step 4 check (gate 1): object STL in -> stitched PLY out -> score, for each test object.

    python scripts/step4_demo.py

Expect LOW 3 mm coverage: the AMR odometry error (15 mm per station) is far bigger than 3 mm.
Step 7 (laser tracker poses + registration) is what fixes that. Coverage within 100 mm shows
how much of the surface the views reach.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.score import fmt, load_ply, score  # noqa: E402
from eval.test_objects import make  # noqa: E402
from run import run  # noqa: E402

out = ROOT / "runs" / "step4"
for name, seed in [("cavity_box", 2), ("tilted_plate", 3), ("pipe", 4), ("bracket", 1)]:
    stl = make(name, out / "objects", seed=seed)
    ply = out / f"{name}.ply"
    print(f"=== {name}")
    res = run(stl, ply, out / name, seed=seed)
    if res["found"]:
        print("score: " + fmt(score(stl, load_ply(ply))))
    print()
