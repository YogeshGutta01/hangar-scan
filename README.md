# Hangar Scan Challenge entry

Autonomous multi-robot system that finds an unknown object in the GMR challenge hangar
and scans it into one stitched point cloud (PLY).

**Live demo:** http://104.196.50.53 (upload an STL, watch the robots live or run in the background, download the PLY and report)  
**BOM and write-up:** [`bom/bom.pdf`](bom/bom.pdf) (3 scanners, $319,839) · lower-cost variant [`bom/bom_2scanners.pdf`](bom/bom_2scanners.pdf) (2 scanners, $205,762)  
**Sensor config:** [`config/sensors.yaml`](config/sensors.yaml)  
**Demo video:** [`docs/demo_787.mp4`](docs/demo_787.mp4) (80 s, full Boeing 787 run: 30.4 min simulated, 0 collisions)

**Hardware** (all real products, specs in `config/sensors.yaml` with datasheet links,
prices in `bom/bom.pdf`):
- 6 × Livox Mid-360 lidars on the 12 m catwalk find the object and build a coarse model.
- 3 × Leica RTC360 laser scanners do the scanning: 2 on MiR600 ground units, each on an
  Ewellix LIFTKIT-0S-601 lift column (scanner at 1.4 to 2.8 m), and 1 hung upside down
  under the hangar crane's trolley.
- 17 perception sensors in total (6 Mid-360, 3 RTC360, 4 SICK microScan3 and 4 RealSense
  D435 built into the MiR600s), within the 20-sensor limit.

**How it works**
1. Search: the overview lidars compare live returns with the hangar STL to find the object
   and build a 10 cm occupancy model (occupied / free / never seen).
2. Plan: scanner stations are chosen greedily for the most not-yet-seen surface per second
   of work, at the 3 mm or 6 mm resolution setting, counting a surface as covered only
   within the range where the point spacing stays near 3 mm. Work is balanced between the
   crane and the ground units.
3. Scan: ground units drive A* paths (straight segments) and only into space the sensors
   have seen empty; the column is raised only where the space above was seen empty.
   A second round, planned from the first scans, sends them under the aircraft.
   The two units share their commanded routes and give way to each other; the simulator
   checks every body against the object, the hangar and the other unit (rule 17).
4. Register: every scan is aligned to the known hangar walls, floor and catwalks
   (point-to-plane ICP against the hangar STL), which removes odometry / crane errors.
5. Merge: the scans are cropped to the object region, hangar structure is removed, and
   the cloud is thinned to 3 mm voxels tile by tile, so an aircraft fits in memory.

**Results** (simulation, realistic sensor noise, see `eval/`):

| Object | Coverage @3 mm | @100 mm | RMS | Time | Collisions |
| --- | --- | --- | --- | --- | --- |
| Boeing 787-10, 3 scanners | 78.1% | 95.2% | 1.19 mm | 30.4 min | 0 |
| Tilted plate (4.4 m), 3 scanners | 94.8% | 100% | 1.07 mm | 14.9 min | 0 |
| Boeing 787-10, 2 scanners (`--ground-units 1`) | 79.7% | 96.5% | 1.20 mm | 37.5 min | 0 |
| Tilted plate (4.4 m), 2 scanners | 94.5% | 100% | 1.06 mm | 24.8 min | 0 |

## Quick start

```bash
bash setup_mac.sh                                    # macOS: creates the "hangar" conda env
conda activate hangar
# Linux / other: python3.11 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python run.py --check                                # validates config + hangar map
python run.py --object path/to/object.stl --out scan.ply
python run.py --object path/to/object.stl --out scan.ply --ground-units 1   # 2-scanner variant
```

Scoring and checks:

```bash
python eval/score.py object.stl scan.ply         # score a run (small objects)
python eval/score_large.py object.stl scan.ply   # streaming scorer for aircraft-size clouds
python scripts/step3_demo.py                     # lidar search on 5 test objects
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
| `assets/` | `hangar.stl` (the only map the pipeline reads) |
| `bom/` | `bom.csv` → `bom.pdf` (with the write-up), `make_bom.py` |
| `sim/` | world, robots, collision checks |
| `sim/truth/` | **the only simulator code that loads the object STL** (raycasting for simulated sensors) |
| `pipeline/` | search, view planning, pose estimation, registration, merge. Never reads the object STL |
| `eval/` | self-scoring against the object STL (development only, never used by the pipeline) |
| `web/` | upload/download web app and 3D viewer |

## Rule compliance

Only `sim/truth/` and `eval/` open the object STL. Every point in the output comes from a
simulated sensor measurement, stitched with estimated (not ground-truth) poses.

## Product models in the viewer

- MiR600: mesh from the `mir_description` ROS package of
  [match-ROS/match_mobile_robotics](https://github.com/match-ROS/match_mobile_robotics)
  (BSD licence, © DFKI GmbH), decimated by `scripts/build_models.py`.
- Ewellix LIFTKIT-0S-601 and Leica RTC360: no public CAD exists, so `web/static/viewer.js`
  builds them from datasheet dimensions (column 0.975 m retracted, 1.4 m stroke; scanner
  120 × 240 × 230 mm). The column moves with each scan; the scanner's 360 × 300° field of
  view is drawn while it scans.
- three.js (MIT), vendored in `web/static/vendor/`.

## Tools used

- **Claude (Anthropic)**: an AI assistant that helped write and test the code, research hardware specs and prices, and draft the BOM and docs. I made the design decisions, reviewed the results and ran everything on my own machine.
- **Python 3.11** with Open3D, trimesh, python-fcl, manifold3d, NumPy and SciPy for the simulation, raycasting, collision checks and scoring.
- **three.js** for the web viewer, **FastAPI** for the web app and **ReportLab** for the BOM PDF.
