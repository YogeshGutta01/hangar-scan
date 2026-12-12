# Hangar Scan Challenge entry

Autonomous multi-robot system that finds an unknown object in the GMR challenge hangar
and scans it into one stitched point cloud (PLY).

## Quick start

```bash
bash setup_mac.sh                                    # macOS: creates the "hangar" conda env
conda activate hangar
python run.py --check                                # validates config + hangar map
python run.py --object path/to/object.stl --out scan.ply
```

Step checks:

```bash
python scripts/step2_demo.py     # simulated camera, lidar and collision log
python scripts/step3_demo.py     # lidar search on 5 test objects
python scripts/step4_demo.py     # gate 1: STL in, PLY out, scored
python scripts/step6_demo.py     # floor patrol, 2 ground units, crane head, laser trackers: before/after
python scripts/watch.py          # watch a scan live in a 3D window (try: bracket 0)
python eval/score.py object.stl scan.ply   # score any run
```

Web app (upload an STL, watch it live in 3D, download the PLY and a report):

```bash
uvicorn web.app:app --port 8000          # then open http://localhost:8000
```

Docker (the same web app; the judges' local route):

```bash
docker build -t hangar-scan .
docker run -p 8000:8000 -v hangar-runs:/data hangar-scan
```

API: `POST /runs` (multipart `file`=STL, optional `seed`) returns a run id;
`GET /runs/{id}` status and progress; `GET /runs/{id}/scan.ply`; `GET /runs/{id}/report`;
`WS /runs/{id}/live` streams the run's events. `python run.py ... --replay` writes the same
`replay.jsonl` that the viewer plays.

## Folder map

| Folder | Contents |
| --- | --- |
| `config/` | `sensors.yaml` (FOV, range, resolution, noise, datasheet link per sensor), `robots.yaml` |
| `assets/` | `hangar.stl` (the only map the pipeline reads), robot models |
| `sim/` | world, robots, collision checks |
| `sim/truth/` | **the only simulator code that loads the object STL** (raycasting for simulated sensors) |
| `pipeline/` | search, view planning, pose estimation, registration, merge. Never reads the object STL |
| `eval/` | self-scoring against the object STL (development only, never used by the pipeline) |
| `web/` | upload/download web app and 3D viewer |

## Rule compliance

Only `sim/truth/` and `eval/` open the object STL. Every point in the output comes from a
simulated sensor measurement, stitched with estimated (not ground-truth) poses.

## Tools used

- **Claude (Anthropic)**: an AI assistant that helped write and test the code, research hardware specs and prices, and draft the BOM and docs. I made the design decisions, reviewed the results and ran everything on my own machine.
- **Python 3.11** with Open3D, trimesh, python-fcl, manifold3d, NumPy and SciPy for the simulation, raycasting, collision checks and scoring.
- **Plotly** for the 3D design view and **ReportLab** for the BOM PDF.
