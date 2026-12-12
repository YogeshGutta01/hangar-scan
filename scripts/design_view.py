"""Interactive 3D view of the final design: hangar, the 787 sample object, and every piece
of hardware from the BOM in a typical scan moment. Writes web/design.html (open in a browser; loads plotly.js from cdn.plot.ly).

    python scripts/design_view.py

Presentation only: the object STL is loaded here to show context. The pipeline never reads it.
"""
from pathlib import Path
import sys

import numpy as np
import open3d as o3d
import plotly.graph_objects as go
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.search import overview_lidar_poses  # noqa: E402

traces = []


def mesh_trace(m, color, name, opacity=1.0, hover=None, group=None, show=True):
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    return go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                     color=color, opacity=opacity, name=name, legendgroup=group or name,
                     showlegend=show, hoverinfo="text", text=hover or name, flatshading=True,
                     lighting=dict(ambient=0.55, diffuse=0.7, specular=0.1))


def box(center, size, color, name, hover=None, group=None, show=True, yaw=0.0):
    b = trimesh.creation.box(extents=size)
    b.apply_transform(trimesh.transformations.rotation_matrix(yaw, (0, 0, 1)))
    b.apply_translation(center)
    traces.append(mesh_trace(b, color, name, hover=hover, group=group, show=show))


def line(pts, color, name, width=6, group=None, show=False, dash=None, hover=None):
    p = np.asarray(pts, float)
    traces.append(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="lines", name=name,
                               legendgroup=group or name, showlegend=show, hoverinfo="text",
                               text=hover or name, line=dict(color=color, width=width, dash=dash)))


def frustum(cam, target, w, h, color, group, hover):
    """Pyramid from the camera to a w x h rectangle at the target (the Zivid FOV at standoff)."""
    cam, target = np.asarray(cam, float), np.asarray(target, float)
    f = target - cam
    f /= np.linalg.norm(f)
    up = np.array([0, 0, 1.0]) if abs(f[2]) < 0.9 else np.array([1.0, 0, 0])
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    c = [target + sx * w / 2 * r + sy * h / 2 * u for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    v = np.vstack([cam, *c])
    traces.append(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=[0, 0, 0, 0, 1], j=[1, 2, 3, 4, 2],
                            k=[2, 3, 4, 1, 3], color=color, opacity=0.25, legendgroup=group,
                            showlegend=False, hoverinfo="text", text=hover))


# ---------- hangar (cutaway) and object ----------
h = trimesh.load(ROOT / "assets/hangar.stl", force="mesh")
c = h.triangles_center
keep = (c[:, 2] < 24.6) & (c[:, 1] > -35.95) & (c[:, 0] > -39.95)
h = h.submesh([np.where(keep)[0]], append=True)
traces.append(mesh_trace(h, "#9aa3ad", "Hangar (roof, south and west walls hidden)", opacity=0.35))

o = o3d.io.read_triangle_mesh(str(ROOT / "eval/reference/b787_10.stl"))
o = o.simplify_quadric_decimation(25000)
o = trimesh.Trimesh(np.asarray(o.vertices), np.asarray(o.triangles))
traces.append(mesh_trace(o, "#e9edf2", "Sample object: GMR b787_10 (context only)", opacity=0.9))

# ---------- overview lidars ----------
G = "6x Livox Mid-360 overview lidar"
for k, (n, T) in enumerate(overview_lidar_poses().items()):
    p = T[:3, 3]
    box(p, (0.065, 0.065, 0.06), "#ff8c1a", G, show=(k == 0), group=G,
        hover=f"{n}: Livox Mid-360, 12 m catwalk, hung upside down. 360x59 deg, 40 m range")
    line([p, p + (0, 0, 0.35)], "#ff8c1a", G, width=4, group=G)
    # sight lines toward the hangar centre to show coverage
    line([p, (p[0] * 0.15, p[1] * 0.15, 0.0)], "rgba(255,140,26,0.35)", G, width=2, group=G, dash="dot")

# ---------- crane sensor head ----------
G = "Crane sensor head: Zivid 2+ L110 + Leica T-Mac"
head = np.array([-12.0, 0.0, 9.6])
line([head + (0, 0, 0.3), (-12.0, 0.0, 20.0)], "#444", G, width=3, group=G)
box(head, (0.8, 0.6, 0.5), "#2f6fde", G, group=G, show=True,
    hover="Crane sensor head on the existing overhead crane: Zivid 2+ L110 looking down, Leica T-Mac on top")
frustum(head - (0, 0, 0.25), head - (0, 0, 1.35), 1.09, 0.85, "#2f6fde", G,
        "Zivid 2+ L110 FOV: 1090 x 850 mm at 1.1 m")
tmac_crane = head + (0.3, 0.2, 0.35)
box(tmac_crane, (0.18, 0.18, 0.18), "#d62728", G, group=G, show=False, hover="Leica T-Mac (crane head)")


# ---------- ground units ----------
def ground_unit(name, base_xy, yaw, cam, target, color):
    G = f"{name}: MiR600 + lift + CRX-20iA/L + Zivid 2+ M130"
    bx, by = base_xy
    box((bx, by, 0.161), (1.35, 0.91, 0.322), "#3a3f47", G, group=G, show=True, yaw=yaw,
        hover=f"{name}: MiR600 (1.35 x 0.91 m, 600 kg payload), with 2 SICK microScan3 + 2 RealSense D435 built in")
    box((bx, by, 0.322 + 0.5), (0.3, 0.3, 1.0), "#7f8c99", G, group=G, show=False,
        hover="Lift column (product chosen in Step 6)")
    base = np.array([bx, by, 1.35])
    cam = np.asarray(cam, float)
    # simple 3-link arm drawing: shoulder up, elbow out, wrist to camera
    shoulder = base + (0, 0, 0.25)
    d = cam - shoulder
    elbow = shoulder + 0.5 * d + np.array([0, 0, 0.35])
    line([base, shoulder, elbow, cam], "#f2c200", G, width=14, group=G,
         hover=f"{name}: FANUC CRX-20iA/L, 1.418 m reach")
    box(cam, (0.23, 0.12, 0.09), color, G, group=G, show=False, hover=f"{name}: Zivid 2+ M130")
    frustum(cam, target, 0.79, 0.65, color, G, "Zivid 2+ M130 FOV: 790 x 650 mm at 1.3 m")
    tmac = elbow + (0, 0, 0.0)
    tm = cam + (0, 0, 0.15)
    box(tm, (0.14, 0.14, 0.14), "#d62728", G, group=G, show=False, hover=f"Leica T-Mac ({name})")
    return tm


tm_a = ground_unit("Ground unit A", (2.0, -11.5), 0.0, (2.0, -10.6, 2.1), (2.0, -10.4, 3.2), "#18a558")
tm_b = ground_unit("Ground unit B", (20.0, 6.0), np.pi / 2, (20.0, 4.4, 2.4), (20.0, 3.0, 4.5), "#18a558")

# ---------- laser trackers ----------
G = "3x Leica AT960 laser tracker"
for k, (pos, tgt, who) in enumerate([((-30, -28), tmac_crane, "crane head"),
                                     ((14, -30), tm_a, "ground unit A"),
                                     ((33, 22), tm_b, "ground unit B")]):
    top = np.array([pos[0], pos[1], 1.6])
    for a in (0, 2.1, 4.2):
        line([top - (0, 0, 0.3), (pos[0] + 0.6 * np.cos(a), pos[1] + 0.6 * np.sin(a), 0)], "#555", G, width=3, group=G)
    box(top, (0.29, 0.23, 0.48), "#d62728", G, group=G, show=(k == 0),
        hover=f"Leica AT960-MR on stand, tracking the T-Mac on the {who}. 6-DoF to 15 um + 6 um/m")
    line([top + (0, 0, 0.1), tgt], "rgba(214,39,40,0.8)", G, width=3, group=G, dash="dash",
         hover=f"Laser line of sight to the {who}")

fig = go.Figure(traces)

# camera presets: plotly scene cameras are in normalised units ((v - mid) / largest range, explicit axis ranges)
allpts = np.vstack([np.c_[t.x, t.y, t.z] for t in traces if t.x is not None])
lo, hi = allpts.min(0), allpts.max(0)
mid, rmax = (lo + hi) / 2, (hi - lo).max()
print("scene bounds", lo.round(2), hi.round(2))
norm = lambda v: dict(zip("xyz", ((np.asarray(v, float) - mid) / rmax).tolist()))


def view(name, target, eye_offset):
    t = np.asarray(target, float)
    return dict(label=name, method="relayout",
                args=[{"scene.camera": dict(center=norm(t), eye=norm(t + np.asarray(eye_offset)),
                                            up=dict(x=0, y=0, z=1))}])


views = [view("Whole hangar", (0, 0, 3), (-50, -62, 38)),
         view("Ground unit A (under wing)", (2, -10.8, 1.6), (-3.5, -5, 1.6)),
         view("Ground unit B (fuselage)", (20, 5, 1.8), (4, 5, 1.8)),
         view("Crane head", (-12, 0, 9.5), (-4, -5, 3)),
         view("Laser tracker", (14, -30, 1), (-3, -3, 1.5))]
fig.update_layout(
    title="Final design: 20 sensors, overview lidars + crane head + 2 ground units + 3 laser trackers",
    paper_bgcolor="#111418", font=dict(color="#e6e6e6"),
    legend=dict(bgcolor="rgba(0,0,0,0.4)", itemclick="toggle"),
    scene=dict(aspectmode="manual", bgcolor="#111418",
               aspectratio=dict(zip("xyz", ((hi - lo) / rmax).tolist())),
               xaxis=dict(visible=False, range=[lo[0], hi[0]]), yaxis=dict(visible=False, range=[lo[1], hi[1]]),
               zaxis=dict(visible=False, range=[lo[2], hi[2]]),
               ),
    margin=dict(l=0, r=0, t=40, b=0),
    updatemenus=[dict(type="buttons", direction="down", x=0.01, y=0.93, xanchor="left",
                      bgcolor="#2a2f36", font=dict(color="#e6e6e6"), buttons=views)])
fig.update_layout(scene_camera=views[0]["args"][0]["scene.camera"])
out = ROOT / "web/design.html"
out.parent.mkdir(exist_ok=True)
html = fig.to_html(include_plotlyjs="cdn", full_html=True)
head = ('<title>Hangar scan final design</title>\n'
        '<meta name="claude:search" content="Interactive 3D model of the hangar scanning system: an aircraft hangar '
        'with six overhead lidars, a crane-hung camera head, two mobile robot arms with 3D cameras and three laser '
        'trackers. Rotate and zoom, toggle each subsystem in the legend, and jump to close-up views.">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<style>html,body{margin:0;height:100%;background:#111418}.plotly-graph-div{height:100vh!important}</style>')
html = html.replace("<head>", "<head>\n" + head, 1)
out.write_text(html)
print("wrote", out, f"{out.stat().st_size/1e6:.1f} MB")
