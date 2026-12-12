"""HTML report for one web run (reporting side; scores against the uploaded object STL).

    python -m eval.report RUN_DIR OBJECT_STL

Reads result.json, stdout.log and scan.ply from RUN_DIR and writes RUN_DIR/report.html.
The self-score uses the judges' rules from eval/score.py. It is a check for us, not an
input to the pipeline: the scan is already written before this runs.
"""
import html
import json
import sys
from pathlib import Path

MAX_SCORE_POINTS = 6_000_000      # above this the scorer needs more memory than a small host has


def main(run_dir: Path, stl: Path):
    res = json.loads((run_dir / "result.json").read_text()) if (run_dir / "result.json").exists() else {}
    log = (run_dir / "stdout.log").read_text() if (run_dir / "stdout.log").exists() else ""
    score_html = "<p>Self-score skipped.</p>"
    if res.get("found") and res.get("points", 0) and res["points"] <= MAX_SCORE_POINTS:
        try:
            from eval.score import load_ply, score
            s = score(stl, load_ply(run_dir / "scan.ply"))
            res["self_score"] = s
            score_html = ("<table>" + "".join(f"<tr><th>{k}</th><td>{v:.4g}</td></tr>" if isinstance(v, float)
                                               else f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in s.items())
                          + "</table>")
            (run_dir / "result.json").write_text(json.dumps(res, indent=2))
        except Exception as e:                                  # report anyway
            score_html = f"<p>Self-score failed: {html.escape(str(e))}</p>"
    rows = "".join(f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>"
                   for k, v in res.items() if k != "self_score")
    t = res.get("sim_time_s")
    page = f"""<!doctype html><meta charset="utf-8"><title>Hangar scan report</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:900px;margin:2em auto;padding:0 1em;color:#222}}
th{{text-align:left;padding-right:1.5em;font-weight:600}}td,th{{padding:3px 0}}
pre{{background:#f4f4f6;padding:1em;overflow:auto;font-size:12px}}</style>
<h1>Hangar scan report</h1>
<p>Simulated scan time: <b>{(t or 0) / 60:.1f} min</b>. Collisions: <b>{res.get('collisions', '?')}</b>.
Points in the PLY: <b>{res.get('points', 0):,}</b>.</p>
<p><a href="scan.ply">Download scan.ply</a> · <a href="../../viewer.html?run={run_dir.name}">Open the 3D replay</a></p>
<h2>Run summary</h2><table>{rows}</table>
<h2>Self-score (judges' rules: 3 mm coverage, points beyond 100 mm dropped)</h2>{score_html}
<h2>Pipeline log</h2><pre>{html.escape(log)}</pre>
"""
    (run_dir / "report.html").write_text(page)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
