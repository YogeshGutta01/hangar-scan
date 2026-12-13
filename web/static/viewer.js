// 3D replay of one run: plays replay.jsonl (finished run) or follows it as it is written (live).
// Everything is on simulated time; the speed slider sets how many simulated seconds pass per real second.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { STLLoader } from "./vendor/STLLoader.js";

const $ = (id) => document.getElementById(id);
const runId = new URLSearchParams(location.search).get("run");

// ---------- scene ----------
const renderer = new THREE.WebGLRenderer({ canvas: $("c"), antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0f1317);
const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 1000);
camera.up.set(0, 0, 1);
camera.position.set(10, -105, 70);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0, 4);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.2);
sun.position.set(30, -40, 60);
scene.add(sun);
function resize() {
  renderer.setSize(innerWidth, innerHeight, false);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize);
resize();
controls.addEventListener("start", () => { $("follow").checked = false; });

// hangar: the only map the pipeline has
// cutaway: draw only back faces, so walls between the camera and the hangar's inside vanish
const layers = { object: new THREE.Group(), cloud: new THREE.Group(), hangar: new THREE.Group(), robots: new THREE.Group(), paths: new THREE.Group() };
Object.values(layers).forEach((g) => scene.add(g));
// The hangar is split into roof, four walls and the rest; the roof and the walls on the
// camera's side are hidden each frame so the inside stays visible from any angle.
const cut = {};
const IN = { x: 40.0, y: 36.0, roof: 24.5 };
new STLLoader().load("hangar.stl", (g) => {
  const P = g.attributes.position.array, parts = { roof: [], xp: [], xn: [], yp: [], yn: [], rest: [] };
  for (let i = 0; i < P.length; i += 9) {
    const cx = (P[i] + P[i + 3] + P[i + 6]) / 3, cy = (P[i + 1] + P[i + 4] + P[i + 7]) / 3, cz = (P[i + 2] + P[i + 5] + P[i + 8]) / 3;
    const k = cz > IN.roof ? "roof" : cx > IN.x - 0.05 ? "xp" : cx < -IN.x + 0.05 ? "xn" : cy > IN.y - 0.05 ? "yp" : cy < -IN.y + 0.05 ? "yn" : "rest";
    for (let j = 0; j < 9; j++) parts[k].push(P[i + j]);
  }
  const mat = new THREE.MeshLambertMaterial({ color: 0xa3a7ab, side: THREE.DoubleSide });
  for (const [k, arr] of Object.entries(parts)) {
    const gg = new THREE.BufferGeometry();
    gg.setAttribute("position", new THREE.Float32BufferAttribute(arr, 3));
    gg.computeVertexNormals();
    cut[k] = new THREE.Mesh(gg, k === "rest" ? mat : mat.clone());
    layers.hangar.add(cut[k]);
  }
});
function updateCutaway() {
  if (!cut.rest) return;
  const c = camera.position;
  cut.roof.visible = c.z < IN.roof - 1;
  cut.xp.visible = c.x < IN.x; cut.xn.visible = c.x > -IN.x;
  cut.yp.visible = c.y < IN.y; cut.yn.visible = c.y > -IN.y;
}
// the uploaded object, for display only: drawn so the scan can be seen painted onto it.
// The scan pipeline never reads this file; only the simulator does.
let objectMesh = null;
function loadObject() {
  new STLLoader().load(`runs/${runId}/object.stl`, (g) => {
    g.computeVertexNormals();
    objectMesh = new THREE.Mesh(g, new THREE.MeshLambertMaterial({ color: 0x8c949c, polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 2 }));
    layers.object.add(objectMesh);
  });
}

// ---------- growing point clouds ----------
function cloud(size, vertexColors, color) {
  const geo = new THREE.BufferGeometry();
  const o = { cap: 0, n: 0, geo, pos: null, col: null, tag: null };
  o.grow = (cap) => {
    const pos = new Float32Array(cap * 3), col = new Float32Array(cap * 3), tag = new Uint8Array(cap);
    if (o.pos) { pos.set(o.pos.subarray(0, o.n * 3)); col.set(o.col.subarray(0, o.n * 3)); tag.set(o.tag.subarray(0, o.n)); }
    o.pos = pos; o.col = col; o.tag = tag; o.cap = cap;
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
  };
  o.grow(200000);
  o.add = (flatMm, colorFn, tag = 0) => {
    const k = flatMm.length / 3;
    if (o.n + k > o.cap) o.grow(Math.max(o.cap * 2, o.n + k));
    const P = o.pos, C = o.col, base = o.n * 3;
    for (let i = 0; i < 3 * k; i++) P[base + i] = flatMm[i] * 0.001;
    o.tag.fill(tag, o.n, o.n + k);
    if (colorFn) for (let i = 0; i < k; i++) { const c = colorFn(P[base + 3 * i + 2], tag); C[base + 3 * i] = c[0]; C[base + 3 * i + 1] = c[1]; C[base + 3 * i + 2] = c[2]; }
    o.n += k;
    o.dirty = true;
  };
  o.reset = () => { o.n = 0; o.dirty = true; };
  o.recolor = (fn) => { for (let i = 0; i < o.n; i++) o.col.set(fn(o.pos[3 * i + 2], o.tag[i]), 3 * i); o.dirty = true; };
  o.flush = () => {
    if (!o.dirty) return;
    geo.attributes.position.needsUpdate = true;
    geo.attributes.color.needsUpdate = true;
    geo.setDrawRange(0, o.n);
    geo.computeBoundingSphere();
    o.dirty = false;
  };
  o.points = new THREE.Points(geo, new THREE.PointsMaterial({ size, vertexColors, sizeAttenuation: true, ...(color !== undefined ? { color } : {}) }));
  layers.cloud.add(o.points);
  return o;
}
const scan = cloud(0.012, true);
const hits = cloud(0.05, false, 0xf2c200);
const VIRIDIS = [[0.267, 0.005, 0.329], [0.283, 0.141, 0.458], [0.254, 0.265, 0.53], [0.207, 0.372, 0.553], [0.164, 0.471, 0.558],
  [0.128, 0.567, 0.551], [0.135, 0.659, 0.518], [0.267, 0.749, 0.441], [0.478, 0.821, 0.318], [0.741, 0.873, 0.15], [0.993, 0.906, 0.144]];
let zLo = 0, zHi = 4;
const SENSOR_COLORS = { 1: [0.88, 0.27, 0.55], 2: [0.24, 0.48, 1.0] };   // 1 ground Zivid 2+ M130, 2 crane Zivid 2+ L110
let colorMode = "sensor";
function pointColor(z, tag) { return colorMode === "sensor" && SENSOR_COLORS[tag] ? SENSOR_COLORS[tag] : heightColor(z); }
function heightColor(z) {
  const u = Math.min(1, Math.max(0, (z - zLo) / (zHi - zLo || 1))) * (VIRIDIS.length - 1);
  const i = Math.min(VIRIDIS.length - 2, Math.floor(u)), f = u - i;
  return VIRIDIS[i].map((a, k) => a + (VIRIDIS[i + 1][k] - a) * f);
}

// ---------- agents ----------
const ORANGE = 0xff9a1f, BLUE = 0x4d8dff, GREEN = 0x5be37d, RED = 0xff4d4d;
const START = { ground_1: [-38, -34.5, 0], ground_2: [38, 34.5, Math.PI], crane: [-12, 6, 17] };
function line(color, n = 2, opts = {}) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  const m = opts.dashed ? new THREE.LineDashedMaterial({ color, dashSize: 0.3, gapSize: 0.2 }) : new THREE.LineBasicMaterial({ color, transparent: true, opacity: opts.opacity ?? 1 });
  const l = new (opts.segments ? THREE.LineSegments : THREE.Line)(g, m);
  (opts.layer || layers.robots).add(l);
  return l;
}
function setLine(l, pts) {
  const a = l.geometry.attributes.position;
  pts.forEach((p, i) => a.setXYZ(i, p[0], p[1], p[2]));
  a.needsUpdate = true;
  l.geometry.setDrawRange(0, pts.length);
  l.geometry.computeBoundingSphere();
  if (l.computeLineDistances) l.computeLineDistances();
}
function frustum(color) { return line(color, 16, { segments: true }); }
function setFrustum(f, cam, len) {
  // cam: 3x4 row-major [R | t]; camera looks along +z
  const o = [cam[3], cam[7], cam[11]];
  const c = [[-0.33, -0.27], [0.33, -0.27], [0.33, 0.27], [-0.33, 0.27]].map(([a, b]) => [
    o[0] + len * (cam[0] * a + cam[1] * b + cam[2]), o[1] + len * (cam[4] * a + cam[5] * b + cam[6]), o[2] + len * (cam[8] * a + cam[9] * b + cam[10])]);
  const s = [];
  for (let i = 0; i < 4; i++) s.push(o, c[i], c[i], c[(i + 1) % 4]);
  setLine(f, s);
}
// ---------- product models (rule 16) ----------
// MiR600: manufacturer-derived mesh (models/mir600.stl, see scripts/build_models.py).
// Ewellix LIFTKIT-0S-601 and Leica RTC360: no public CAD, built here from datasheet dimensions.
const MAT = {
  mir: new THREE.MeshLambertMaterial({ color: 0xd9dde2 }), mirTrim: new THREE.MeshLambertMaterial({ color: ORANGE }),
  alu: new THREE.MeshLambertMaterial({ color: 0xb8bec6 }), dark: new THREE.MeshLambertMaterial({ color: 0x2b2f35 }),
  leica: new THREE.MeshLambertMaterial({ color: 0xc9312f }), glass: new THREE.MeshLambertMaterial({ color: 0x111418 }),
};
let mirGeom = null;
const mirWaiting = [];
new STLLoader().load("models/mir600.stl", (g) => { g.computeVertexNormals(); mirGeom = g; mirWaiting.splice(0).forEach((f) => f(g)); });
function withMir(f) { if (mirGeom) f(mirGeom); else mirWaiting.push(f); }
function rounded(w, d, h, r, mat) {           // rounded-corner slab (extruded outline), centred, z up
  const s = new THREE.Shape(), x = w / 2 - r, y = d / 2 - r;
  s.moveTo(-x, -d / 2); s.lineTo(x, -d / 2); s.absarc(x, -y, r, -Math.PI / 2, 0); s.lineTo(w / 2, y);
  s.absarc(x, y, r, 0, Math.PI / 2); s.lineTo(-x, d / 2); s.absarc(-x, y, r, Math.PI / 2, Math.PI);
  s.lineTo(-w / 2, -y); s.absarc(-x, -y, r, Math.PI, 1.5 * Math.PI);
  const g = new THREE.ExtrudeGeometry(s, { depth: h, bevelEnabled: false, curveSegments: 6 });
  g.translate(0, 0, -h / 2);
  return new THREE.Mesh(g, mat);
}
function makeRTC360() {
  // Leica RTC360: 120 x 240 x 230 mm (L x W x H), 5.35 kg. Base, rotating yoke body with
  // two side arms, the mirror drum between them, carry handle on top. Origin = optical centre.
  const g = new THREE.Group();
  const base = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.075, 0.03, 32), MAT.dark);
  base.rotation.x = Math.PI / 2; base.position.z = -0.115; g.add(base);
  const head = new THREE.Group(); g.add(head); g.userData.head = head;     // spins about z while scanning
  const body = rounded(0.12, 0.24, 0.09, 0.02, MAT.leica); body.position.z = -0.055; head.add(body);
  for (const sgn of [-1, 1]) {
    const arm = rounded(0.11, 0.045, 0.16, 0.015, MAT.leica); arm.position.set(0, sgn * 0.0975, 0.06); head.add(arm);
  }
  const drum = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.15, 32), MAT.glass);
  drum.position.z = 0.0; head.add(drum);                                      // mirror axis along y
  const handle = new THREE.Mesh(new THREE.TorusGeometry(0.1, 0.012, 8, 24, Math.PI), MAT.dark);
  handle.rotation.x = Math.PI / 2; handle.position.z = 0.115; head.add(handle);
  return g;
}
function makeLiftKit() {
  // Ewellix LIFTKIT-0S-601 (3-stage telescopic column): retracted 0.975 m, stroke 1.4 m.
  // Outer profile ~ 0.165 x 0.135 m, inner stages step down; set(ext) moves the stages.
  const g = new THREE.Group();
  const stages = [[0.165, 0.135], [0.145, 0.115], [0.125, 0.095]].map(([w, d], i) => {
    const m = rounded(w, d, 0.92, 0.012, i ? MAT.alu : MAT.dark); g.add(m); return m;
  });
  const top = rounded(0.2, 0.2, 0.02, 0.01, MAT.dark); g.add(top);
  g.userData.set = (ext) => {                 // z = 0 at the deck
    stages[0].position.z = 0.46;
    stages[1].position.z = 0.46 + 0.015 + ext / 2;
    stages[2].position.z = 0.46 + 0.03 + ext;
    top.position.z = 0.975 + ext;
    return 0.975 + ext;
  };
  g.userData.set(0);
  return g;
}
function makeGroundUnit() {
  const g = new THREE.Group();
  withMir((geom) => { const m = new THREE.Mesh(geom, MAT.mir); g.add(m); });
  const stripe = rounded(1.352, 0.912, 0.03, 0.08, MAT.mirTrim); stripe.position.z = 0.08; g.add(stripe);
  const lift = makeLiftKit(); lift.position.z = 0.322; g.add(lift);
  const sc = makeRTC360(); g.add(sc);
  const fov = makeAmrSensorFov(); g.add(fov);
  g.userData = { lift, sc, fov, set(ext) { sc.position.z = 0.322 + lift.userData.set(ext) + 0.135; } };
  g.userData.set(0);
  return g;
}
function makeAmrSensorFov() {
  // MiR600 built-in sensors (config/sensors.yaml): two SICK microScan3 safety lidars at
  // opposite corners, 275 deg fan, 4 m protective field; two RealSense D435 at the front,
  // 87 x 58 deg, drawn to 3 m (mounts as in sim/robots.py D435_MOUNTS).
  const g = new THREE.Group(); g.visible = false;
  const mat = new THREE.LineBasicMaterial({ color: 0x9fd3ff, transparent: true, opacity: 0.45 });
  for (const [x, y, dir] of [[0.675, 0.455, 45], [-0.675, -0.455, 225]]) {
    const pts = [new THREE.Vector3(0, 0, 0)];
    for (let k = 0; k <= 55; k++) {
      const a = THREE.MathUtils.degToRad(dir - 137.5 + 275 * k / 55);
      pts.push(new THREE.Vector3(4 * Math.cos(a), 4 * Math.sin(a), 0));
    }
    pts.push(new THREE.Vector3(0, 0, 0));
    const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat); l.position.set(x, y, 0.2); g.add(l);
  }
  const h = Math.tan(THREE.MathUtils.degToRad(43.5)), v = Math.tan(THREE.MathUtils.degToRad(29)), L = 3;
  for (const [y, yaw] of [[0.40, 20], [-0.40, -20]]) {
    const c = [[1, h, v], [1, -h, v], [1, -h, -v], [1, h, -v]].map(([a, b, d]) => new THREE.Vector3(a * L, b * L, d * L));
    const seg = [];
    for (let k = 0; k < 4; k++) seg.push(new THREE.Vector3(), c[k], c[k], c[(k + 1) % 4]);
    const f = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(seg), mat);
    f.rotation.set(0, THREE.MathUtils.degToRad(25), THREE.MathUtils.degToRad(yaw), "ZYX");
    f.position.set(0.68, y, 0.30); g.add(f);
  }
  return g;
}
function makeCraneHead() {
  // Head under the crane trolley: hoist block, cross plate, RTC360 hung upside down
  // (optical centre at the event position; its 60 deg blind cone points up at the roof).
  const g = new THREE.Group();
  const block = rounded(0.5, 0.36, 0.3, 0.04, new THREE.MeshLambertMaterial({ color: 0xf2c200 })); block.position.z = 0.55; g.add(block);
  const plate = rounded(0.6, 0.6, 0.03, 0.05, MAT.dark); plate.position.z = 0.27; g.add(plate);
  const sc = makeRTC360(); sc.rotation.x = Math.PI; g.add(sc);
  g.userData = { sc };
  return g;
}
function makeFov(upsideDown) {
  // RTC360 field of view: 360 deg x 300 deg, i.e. everything except a 60 deg cone (blind
  // under the instrument). Drawn as a wire sphere sector, radius = the setting's useful range.
  const geo = new THREE.SphereGeometry(1, 36, 18, 0, 2 * Math.PI, 0, (150 / 180) * Math.PI);
  geo.rotateX(Math.PI / 2);                   // sphere pole from +y to +z
  if (upsideDown) geo.rotateX(Math.PI);
  const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: GREEN, wireframe: true, transparent: true, opacity: 0.07 }));
  m.visible = false; scene.add(m);
  return m;
}

function makeMid360() {
  // Livox Mid-360: 65 x 65 x 60 mm, 265 g. Square base, round window head. Origin = optical centre.
  const g = new THREE.Group();
  const base = rounded(0.065, 0.065, 0.03, 0.008, MAT.dark); base.position.z = -0.015; g.add(base);
  const win = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.032, 0.03, 32), MAT.glass);
  win.rotation.x = Math.PI / 2; win.position.z = 0.015; g.add(win);
  return g;
}
// Six overview lidars hang upside down from the 12 m catwalk (pipeline/search.py, overview_lidar_poses)
const OVERVIEW = [[-38.2, -34.2], [0, -34.2], [38.2, -34.2], [38.2, 34.2], [0, 34.2], [-38.2, 34.2]];
const overviewFov = [];
for (const [x, y] of OVERVIEW) {
  const m = makeMid360(); m.rotation.x = Math.PI; m.position.set(x, y, 12.3); m.scale.setScalar(6);   // drawn 6x so it is visible at hangar scale
  const bracket = rounded(0.5, 0.5, 0.05, 0.05, MAT.alu); bracket.position.set(x, y, 12.55);
  layers.robots.add(m, bracket);
  // FOV 360 x 59 deg: -7 to +52 deg about the sensor's horizon; upside down that is 7 deg up to 52 deg down
  const geo = new THREE.SphereGeometry(1, 48, 6, 0, 2 * Math.PI, (38 / 180) * Math.PI, (59 / 180) * Math.PI);
  geo.rotateX(Math.PI / 2); geo.rotateX(Math.PI);
  const f = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: 0xf2c200, wireframe: true, transparent: true, opacity: 0.08 }));
  f.position.set(x, y, 12.3); f.scale.setScalar(40); f.visible = false; scene.add(f); overviewFov.push(f);
}

const agents = {};
function agent(name) {
  if (agents[name]) return agents[name];
  const crane = name === "crane";
  const color = crane ? BLUE : ORANGE;
  const body = crane ? makeCraneHead() : makeGroundUnit();
  layers.robots.add(body);
  const a = { name, crane, body, track: [], caps: [], fov: makeFov(crane), dirty: false, path: line(color, 4096, { opacity: 0.5, layer: layers.paths }), arm: line(0xf2c200), fr: frustum(crane ? 0x6fa0ff : GREEN),
    cable: crane ? line(0x888888) : null, bridge: crane ? line(0x555f6a) : null, lastCap: null };
  const s = START[name] || [0, 0, 0];
  a.track.push(crane ? { t: 0, x: s[0], y: s[1], z: s[2] } : { t: 0, x: s[0], y: s[1], yaw: s[2] });
  agents[name] = a;
  return a;
}
["ground_1", "ground_2", "crane"].forEach(agent);
function lerpAngle(a, b, f) { let d = b - a; while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI; return a + d * f; }
function poseAt(a, t) {
  const tr = a.track;
  let lo = 0, hi = tr.length - 1;
  if (t >= tr[hi].t) return { ...tr[hi], i: hi };
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (tr[m].t <= t) lo = m; else hi = m; }
  const p = tr[lo], q = tr[hi], f = (t - p.t) / Math.max(1e-6, q.t - p.t);
  return { x: p.x + (q.x - p.x) * f, y: p.y + (q.y - p.y) * f, z: (p.z ?? 0) + ((q.z ?? 0) - (p.z ?? 0)) * f, yaw: lerpAngle(p.yaw || 0, q.yaw || 0, f), i: lo };
}

// ---------- trackers, collisions, object box ----------
const trackerGroup = new THREE.Group(); layers.robots.add(trackerGroup);
const collGroup = new THREE.Group(); scene.add(collGroup);
let trackers = [];
const laser = line(RED, 2, { dashed: true });
let box = null;

// ---------- events and playback ----------
const events = [];             // sorted by t (applied in this order)
let ai = 0;                    // events[0..ai) are applied
let clock = 0, playing = true, eof = false, tMax = 0, dirtyAll = false, result = null, finalState = null;
const stats = { captures: 0, collisions: 0, phase: "Connecting…", planned: 0, caption: "" };
const ORDER = { phase: 0, found: 1, plan: 2, trackers: 2, patrol: 3, capture: 3, collision: 4, result: 5 };
const D_LABEL = (c) => `${Math.round(c.dur || 60)} s`;
const NAMES = { ground_1: "Ground unit 1", ground_2: "Ground unit 2", crane: "Crane head" };
const stationGroup = new THREE.Group(); scene.add(stationGroup);
const stationMarks = [];

function ingest(lines) {
  const batch = [];
  for (const ln of lines) {
    if (!ln) continue;
    let e; try { e = JSON.parse(ln); } catch { continue; }
    if (e.e === "eof") { eof = true; finalState = e.state; continue; }
    if (e.e === "result") { e.t = tMax; result = e; }
    if (e.t === undefined) e.t = 0;
    tMax = Math.max(tMax, e.t);
    batch.push(e);
    if (e.e === "patrol" || e.e === "capture") {
      const a = agent(e.agent);
      if (e.e === "patrol") a.track.push({ t: e.t, x: e.xy[0], y: e.xy[1], yaw: e.yaw });
      else if (a.crane) {
        a.track.push({ t: e.t - (e.dur || 0), x: e.base[0], y: e.base[1], z: e.base[2] });   // arrived, scanning
        a.track.push({ t: e.t, x: e.base[0], y: e.base[1], z: e.base[2], cap: e });
      } else a.track.push({ t: e.t, x: e.base[0], y: e.base[1], yaw: e.base[2], cap: e });
      if (e.e === "capture") { a.caps.push(e); a.caps.sort((p, q) => p.t - q.t); }
      a.dirty = true;
    }
  }
  if (!batch.length) return;
  if (batch.some((e) => e.t < clock || (ai > 0 && e.t < events[ai - 1].t))) dirtyAll = true;
  events.push(...batch);
  events.sort((p, q) => p.t - q.t || ORDER[p.e] - ORDER[q.e]);
  for (const a of Object.values(agents)) if (a.dirty) { a.track.sort((p, q) => p.t - q.t); }
}

function apply(e) {
  switch (e.e) {
    case "phase": stats.phase = e.label; stats.caption = e.label; break;
    case "found": {
      const [x0, y0, z0] = e.min, [x1, y1, z1] = e.max;
      zLo = Math.max(0, z0 - 0.05); zHi = Math.max(zLo + 0.3, z1 + 0.05);
      if (box) scene.remove(box);
      box = new THREE.Box3Helper(new THREE.Box3(new THREE.Vector3(x0, y0, z0), new THREE.Vector3(x1, y1, z1)), 0xf2c200);
      scene.add(box);
      focus = { c: new THREE.Vector3((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), r: Math.max(x1 - x0, y1 - y0, z1 - z0) };
      scan.points.material.size = Math.min(0.08, Math.max(0.012, focus.r / 800));
      break;
    }
    case "trackers":
      trackerGroup.clear();
      trackers = e.xy;
      for (const [x, y] of e.xy) {
        const m = new THREE.Mesh(new THREE.ConeGeometry(0.25, 0.5, 16), new THREE.MeshLambertMaterial({ color: RED }));
        m.rotation.x = -Math.PI / 2; m.position.set(x, y, 1.6);
        const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 1.35), new THREE.MeshLambertMaterial({ color: 0x999999 }));
        leg.rotation.x = Math.PI / 2; leg.position.set(x, y, 0.68);
        trackerGroup.add(m, leg);
      }
      break;
    case "plan": {
      stats.planned += e.stations.length;
      for (const s of e.stations) {
        const crane = s.agent === "crane";
        const m = new THREE.Mesh(new THREE.TorusGeometry(0.45, 0.05, 6, 24),
          new THREE.MeshBasicMaterial({ color: crane ? BLUE : ORANGE, transparent: true, opacity: 0.55 }));
        m.position.set(s.xyz[0], s.xyz[1], crane ? s.xyz[2] + 0.6 : 0.03);
        m.userData = s;
        stationGroup.add(m); stationMarks.push(m);
      }
      stats.caption = `Plan ${e.round === 2 ? "round 2 (under the aircraft, now that the first scans saw it)" : "round 1 (from the overview-lidar model)"}: ${e.stations.length} scanner stations`;
      break;
    }
    case "patrol":
      if (e.pts.length) hits.add(e.pts);
      stats.caption = stats.phase.startsWith("Search") || stats.phase.startsWith("Floor") ? `${NAMES[e.agent] || e.agent} patrolling the floor` : `${NAMES[e.agent] || e.agent} driving to its next station`;
      break;
    case "capture": {
      scan.add(e.pts, pointColor, e.kind === "crane" ? 2 : 1); stats.captures++; agents[e.agent].lastCap = e;
      const b = e.base;
      for (const m of stationMarks) {
        const s = m.userData;
        if (!m.userData.done && s.agent === e.agent && Math.hypot(s.xyz[0] - b[0], s.xyz[1] - b[1]) < 0.1) { m.userData.done = true; m.material.opacity = 1; m.material.color.set(GREEN); break; }
      }
      stats.caption = `${NAMES[e.agent] || e.agent} finished a Leica RTC360 scan at (${b[0].toFixed(1)}, ${b[1].toFixed(1)}${e.kind === "crane" ? ", " + b[2].toFixed(1) : ""}) m, ${e.res || 6} mm @ 10 m setting`;
      break;
    }
    case "collision": {
      stats.collisions++;
      stats.caption = `Contact detected and logged: ${e.body} with ${e.with}`;
      const s = new THREE.Mesh(new THREE.SphereGeometry(0.3, 16, 12), new THREE.MeshBasicMaterial({ color: RED }));
      if (e.point) s.position.set(...e.point);
      collGroup.add(s);
      break;
    }
  }
}

function resetScene() {
  scan.reset(); hits.reset(); collGroup.clear(); trackerGroup.clear(); trackers = [];
  if (box) { scene.remove(box); box = null; }
  stats.captures = 0; stats.collisions = 0; stats.phase = "Starting"; stats.planned = 0; stats.caption = "";
  stationGroup.clear(); stationMarks.length = 0;
  for (const a of Object.values(agents)) a.lastCap = null;
  ai = 0;
}

let focus = null;
function step(dtReal) {
  const speed = Math.round(Math.pow(500, $("speed").value / 1000));
  $("speedv").textContent = speed + "×";
  if (playing) {
    clock += dtReal * speed;
    const limit = eof ? tMax : Math.max(0, tMax);
    if (clock >= limit) { clock = limit; if (eof && ai >= events.length) playing = false, $("play").textContent = "Replay"; }
  }
  if (dirtyAll) { resetScene(); dirtyAll = false; }
  while (ai < events.length && events[ai].t <= clock) apply(events[ai++]);
  scan.flush(); hits.flush();

  for (const a of Object.values(agents)) {
    const p = poseAt(a, clock);
    // the scan in progress (or the lift moving for it), from the capture's own timing
    const nx = a.caps.find((c) => c.t >= clock);
    let ext = 0, scanning = false;
    if (nx) {
      const L = nx.lift_s || 0, D = nx.dur || 60, e = nx.ext || 0;
      const t3 = nx.t, t2 = t3 - L, t1 = t2 - D, t0 = t1 - L;   // raise, scan, lower
      if (clock >= t0 && clock < t1) ext = L ? e * (clock - t0) / L : e;
      else if (clock >= t1 && clock < t2) { ext = e; scanning = true; }
      else if (clock >= t2 && clock < t3) ext = L ? e * (t3 - clock) / L : 0;
    }
    const sc = a.body.userData.sc;
    if (sc && sc.userData.head) sc.userData.head.rotation.z = scanning ? clock * 0.5 : 0;   // 360 deg sweep
    if (a.crane) {
      a.body.position.set(p.x, p.y, p.z);
      setLine(a.cable, [[p.x, p.y, p.z + 0.7], [p.x, p.y, 20]]);
      setLine(a.bridge, [[p.x, -36, 20], [p.x, 36, 20]]);
    } else {
      a.body.position.set(p.x, p.y, 0);
      a.body.rotation.z = p.yaw;
      a.body.userData.set(ext);
    }
    a.fov.visible = scanning && $("l-robots").checked;
    for (const f of overviewFov) f.visible = $("l-ovfov").checked;
    if (!a.crane) a.body.userData.fov.visible = $("l-amrfov").checked;
    if (scanning) {
      const r = (nx.res || 6) === 3 ? 18 : 9;
      a.fov.scale.setScalar(r);
      const w = new THREE.Vector3(); sc.getWorldPosition(w); a.fov.position.copy(w);
      stats.caption = `${NAMES[a.name]} scanning: Leica RTC360, ${nx.res || 6} mm @ 10 m setting, ${D_LABEL(nx)}${a.crane ? "" : `, lift column up ${(nx.ext || 0).toFixed(2)} m`}`;
    }
    // path so far
    const pts = a.track.slice(0, p.i + 1).map((q) => [q.x, q.y, a.crane ? q.z + 0.25 : 0.05]);
    pts.push([p.x, p.y, a.crane ? p.z + 0.25 : 0.05]);
    setLine(a.path, pts.slice(-4096));
    // arm and camera at the most recent capture, while the unit is still there
    const c = a.lastCap;
    const near = c && clock - c.t < 6 && Math.hypot(p.x - c.base[0], p.y - c.base[1]) < 0.05;
    a.arm.visible = a.fr.visible = false;      // (area-camera frustum: not used with the RTC360)
  }
  // laser line from the nearest tracker to the newest capture
  const last = [...Object.values(agents)].map((a) => a.lastCap).filter(Boolean).sort((p, q) => q.t - p.t)[0];
  laser.visible = !!(last && trackers.length && clock - last.t < 3);
  if (laser.visible) {
    const o = [last.cam[3], last.cam[7], last.cam[11]];
    const tr = trackers.reduce((b, s) => (Math.hypot(s[0] - o[0], s[1] - o[1]) < Math.hypot(b[0] - o[0], b[1] - o[1]) ? s : b));
    setLine(laser, [[tr[0], tr[1], 1.6], o]);
  }

  if (focus && $("follow").checked) {
    const d = Math.max(4, focus.r * 2.2 + 3);
    const want = focus.c.clone().add(new THREE.Vector3(Math.sin(clock / 400) * d * 0.7, -Math.cos(clock / 400) * d * 0.7, d * 0.55));
    controls.target.lerp(focus.c, 0.04);
    camera.position.lerp(want, 0.03);
  }

  // HUD
  $("clock").textContent = (clock / 60).toFixed(1) + " / " + (tMax / 60).toFixed(1) + " min";
  if (!scrubbing) $("scrub").value = tMax ? Math.round(1000 * clock / tMax) : 0;
  $("phase").textContent = stats.phase;
  $("stats").innerHTML = `simulated time <b>${(clock / 60).toFixed(1)} min</b> · scans <b>${stats.captures}${stats.planned ? " / " + stats.planned : ""}</b> · points shown <b>${(scan.n + hits.n).toLocaleString()}</b> · speed <b>${speed}×</b> · collisions <b style="color:${stats.collisions ? "#ff4d4d" : "inherit"}">${stats.collisions}</b>`;
  $("caption").textContent = stats.caption;
  const done = eof && ai >= events.length;
  $("badge").textContent = eof ? (finalState === "failed" ? "failed" : "replay") : "live";
  $("badge").className = "badge" + (eof ? "" : " live");
  if (done && result && !$("result").dataset.shown) {
    $("result").dataset.shown = 1;
    if (!result.self_score) fetch(`runs/${runId}`).then((r) => r.json()).then((s) => {
      if (s.result?.self_score) { result = { ...result, ...s.result }; delete $("result").dataset.shown; }
    });
    $("result").hidden = false;
    const s = result.self_score;
    $("result").innerHTML = result.found
      ? `<b>Result</b><br>${(result.points || 0).toLocaleString()} points in the PLY<br>${result.captures} captures, ${(result.sim_time_s / 60).toFixed(1)} min simulated<br>${result.collisions} collisions` + (s ? `<br>self-score: ${(100 * s.coverage_3mm).toFixed(1)}% within 3 mm` : "")
      : "<b>Result</b><br>The object was not found.";
  }
}

// ---------- controls ----------
for (const [k, g] of Object.entries(layers)) {
  const cb = $("l-" + k);
  if (cb) { g.visible = cb.checked; cb.onchange = () => { g.visible = cb.checked; }; }
}
for (const b of document.querySelectorAll("[data-color]")) b.onclick = () => {
  colorMode = b.dataset.color;
  document.querySelectorAll("[data-color]").forEach((x) => x.classList.toggle("on", x === b));
  scan.recolor(pointColor);
};
function view(pos, target) {
  $("follow").checked = false;
  camera.position.copy(pos);
  controls.target.copy(target);
}
$("v-reset").onclick = () => view(new THREE.Vector3(10, -105, 70), new THREE.Vector3(0, 0, 4));
$("v-top").onclick = () => {
  const c = focus ? focus.c : new THREE.Vector3(0, 0, 0), r = focus ? focus.r : 80;
  view(new THREE.Vector3(c.x, c.y - 0.01, Math.max(8, r * 1.4)), new THREE.Vector3(c.x, c.y, 0));
};
$("v-below").onclick = () => {
  if (!focus) return;
  const c = focus.c, r = focus.r;
  view(new THREE.Vector3(c.x + r * 0.12, c.y - r * 0.32, Math.max(0.4, r * 0.012)), new THREE.Vector3(c.x, c.y, c.z + r * 0.05));
};
$("jump").onclick = () => { clock = tMax; };
$("restart").onclick = () => { clock = 0; dirtyAll = true; playing = true; $("play").textContent = "Pause"; };
let scrubbing = false;
$("play").onclick = () => {
  if (!playing && eof && clock >= tMax) { clock = 0; dirtyAll = true; }
  playing = !playing;
  $("play").textContent = playing ? "Pause" : "Play";
};
$("scrub").addEventListener("pointerdown", () => { scrubbing = true; });
$("scrub").addEventListener("pointerup", () => { scrubbing = false; });
$("scrub").oninput = () => {
  const t = tMax * $("scrub").value / 1000;
  if (t < clock) dirtyAll = true;
  clock = t;
};

// ---------- data feed: WebSocket (live), with a plain download as the fallback ----------
async function loadFile() {
  const r = await fetch(`runs/${runId}/replay.jsonl`);
  if (!r.ok) { stats.phase = "No replay for this run yet"; return; }
  ingest((await r.text()).split("\n"));
  eof = true;
}
let received = 0;
function connect() {
  const u = new URL(`runs/${runId}/live`, location.href);
  u.protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(u);
  let got = false, seen = 0;
  ws.onmessage = (m) => {
    got = true;
    let ls = m.data.split("\n");
    // after a reconnect the server starts from the top again: skip what we already have
    const skip = Math.max(0, Math.min(ls.length, received - seen));
    seen += ls.length;
    ls = ls.slice(skip);
    received += ls.length;
    ingest(ls);
  };
  ws.onerror = () => { if (!got) loadFile(); };
  ws.onclose = () => { if (got && !eof) setTimeout(connect, 2000); };
}
if (!runId) stats.phase = "No run selected: start one from the upload page";
else {
  loadObject();
  fetch(`runs/${runId}`).then((r) => r.json()).then((s) => {
    // finished runs: one plain download (faster than the stream); running ones: live stream
    if (s.state === "done" || s.state === "failed") loadFile().then(() => { finalState = s.state; }); else connect();
    $("name").textContent = s.name || "Hangar scan";
    $("links").innerHTML = `<a href="runs/${runId}/scan.ply">PLY</a> · <a href="runs/${runId}/report">Report</a>`;
  });
}

let prev = performance.now();
renderer.setAnimationLoop((now) => {
  step(Math.min(0.1, (now - prev) / 1000));
  prev = now;
  controls.update();
  updateCutaway();
  renderer.render(scene, camera);
});

// for scripted screenshots (scripts, tests): window.hangarViewer.goto(t, [cx,cy,cz], [tx,ty,tz])
window.hangarViewer = {
  goto(t, cam, target) {
    playing = false; $("follow").checked = false;
    if (t < clock) dirtyAll = true;
    clock = t;
    if (cam) camera.position.set(...cam);
    if (target) controls.target.set(...target);
  },
  // video recording (scripts/record_video.js): stop the live loop, then render one frame at t
  stop() { renderer.setAnimationLoop(null); },
  frame(t, cam, target) {
    this.goto(t, cam, target);
    step(0); controls.update(); updateCutaway(); renderer.render(scene, camera);
    return { clock, events: events.length, eof, tMax, caption: $("caption")?.textContent || "" };
  },
};
