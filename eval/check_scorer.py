"""Check our scorer against GMR's published sample result.

GMR's sample page reports, for its 787-10 run (eval/reference/gmr_sample_scan.ply):
    10.9 % coverage within 100 mm, 0.13 % within 3 mm.

    python eval/check_scorer.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.score import load_ply, score  # noqa: E402

ref = ROOT / "eval" / "reference"
s = score(ref / "b787_10.stl", load_ply(ref / "gmr_sample_scan.ply"), n_samples=2_000_000)
print(f"ours: {100 * s['coverage_100mm']:.2f}% @100mm, {100 * s['coverage_3mm']:.2f}% @3mm  "
      f"(GMR published: 10.9% @100mm, 0.13% @3mm)")
ok = abs(100 * s["coverage_100mm"] - 10.9) < 0.5 and abs(100 * s["coverage_3mm"] - 0.13) < 0.1
print("scorer matches GMR" if ok else "MISMATCH - check eval/score.py")
