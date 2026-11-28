// 3D replay of a recorded search mission (data from `python -m viz.record_mission`).
// Simulation frame: x east, y north, metres, origin at the search area's south-west corner.
// Scene frame (three.js): x east, y up, z south; the area is centred on the origin.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

const DRONE_COLORS = ['#2f80ed', '#f2994a', '#9b51e0', '#27ae60', '#eb5757', '#56ccf2'];
const PHASES = {
  wait: ['On pad, waiting to launch', '#c9ced6'],
  takeoff: ['Take-off and climb', '#56ccf2'],
  transit: ['Flying to its block', '#2f80ed'],
  sweep: ['Sweeping its block', '#27ae60'],
  search: ['Sweeping its band', '#27ae60'],
  hold: ['Held by separation guard', '#f2c94c'],
  rth: ['Return-to-launch', '#f2994a'],
  landing: ['Descent and landing', '#d35400'],
  queued: ['Waiting for swap station', '#8d99ae'],
  swap: ['Battery swap', '#9b51e0'],
  parked: ['Parked', '#4f4f4f'],
  crashed: ['Crashed', '#eb5757'],
};
const AIRBORNE = new Set(['transit', 'sweep', 'search', 'hold', 'rth']);
const LINK_COLORS = { o: '#27ae60', x: '#eb5757', s: '#f2c94c' };
const SPEEDS = [1, 5, 20, 60, 120];
const PERSON = '#d0006f';

const LAYERS = [
  ['map', 'Probability map', true, 'Ground'],
  ['posterior', 'Live posterior instead of prior', false, 'Ground'],
  ['imaged', 'Area imaged', true, 'Ground'],
  ['grid', 'Search blocks', true, 'Ground'],
  ['trails', 'Flight trails', true, 'Drones'],
  ['plans', 'Planned sweeps', true, 'Drones'],
  ['footprints', 'Camera footprints', true, 'Drones'],
  ['links', 'LTE links (frame delivered / lost)', true, 'Network'],
  ['masts', 'LTE masts', true, 'Network'],
  ['person', 'Show the person before they are found', true, 'Incident'],
];

// ------------------------------------------------------------------------------------------------ state
const S = {
  list: [], m: null, t: 0, playing: true, speed: 20, follow: -1, userMoved: false, autoOverviewDone: false,
  layers: Object.fromEntries(LAYERS.map(([k, , on]) => [k, on])),
  lastCovT: -1, lastBeliefIdx: -1, lastLogKey: '', tween: null,
};
const params = new URLSearchParams(location.search);

// ------------------------------------------------------------------------------------------------ renderer
const host = document.getElementById('scene');
const CAPTURE = new URLSearchParams(location.search).get('capture') === '1';   // scripted recording: no antialiasing, render on demand
const renderer = new THREE.WebGLRenderer({ antialias: !CAPTURE, preserveDrawingBuffer: CAPTURE });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
host.appendChild(renderer.domElement);
const labels = new CSS2DRenderer();
labels.domElement.className = 'labels';
host.appendChild(labels.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color('#dfe7ee');
scene.fog = new THREE.Fog('#dfe7ee', 7000, 22000);
const camera = new THREE.PerspectiveCamera(42, 1, 0.5, 60000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.495;
controls.minDistance = 8;
controls.maxDistance = 14000;
controls.addEventListener('start', () => { S.userMoved = true; S.tween = null; });

scene.add(new THREE.HemisphereLight('#ffffff', '#8a9a7b', 1.15));
const sun = new THREE.DirectionalLight('#ffffff', 1.4);
sun.position.set(-3000, 5000, 2500);
scene.add(sun);

const outer = new THREE.Mesh(new THREE.PlaneGeometry(40000, 40000), new THREE.MeshLambertMaterial({ color: '#cbd5c4' }));
outer.rotation.x = -Math.PI / 2;
outer.position.y = -2;
scene.add(outer);

let root = new THREE.Group();
scene.add(root);

function resize() {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h);
  labels.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  drawScrub();
}
window.addEventListener('resize', resize);

// ------------------------------------------------------------------------------------------------ helpers
const $ = (id) => document.getElementById(id);
const mmss = (s) => { s = Math.max(0, Math.round(s)); return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`; };
const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
function label(text, cls = '') {
  const el = document.createElement('div');
  el.className = `lbl ${cls}`;
  el.textContent = text;
  return new CSS2DObject(el);
}
function disposeTree(obj) {
  obj.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach((mt) => { if (mt.map) mt.map.dispose(); mt.dispose(); });
    if (o.isCSS2DObject && o.element.parentNode) o.element.parentNode.removeChild(o.element);
  });
}

// ------------------------------------------------------------------------------------------------ mission model
function prepare(m) {
  const W = m.meta.world_m, H = W / 2;
  const tn = m.terrain.n, tz = m.terrain.z;
  const height = (x, y) => {                       // illustrative terrain, bilinear
    const gx = clamp(x / W, 0, 1) * (tn - 1), gy = clamp(y / W, 0, 1) * (tn - 1);
    const i0 = Math.floor(gx), j0 = Math.floor(gy), i1 = Math.min(i0 + 1, tn - 1), j1 = Math.min(j0 + 1, tn - 1);
    const fx = gx - i0, fy = gy - j0;
    const z = (i, j) => tz[i * tn + j];
    return (z(i0, j0) * (1 - fx) + z(i1, j0) * fx) * (1 - fy) + (z(i0, j1) * (1 - fx) + z(i1, j1) * fx) * fy;
  };
  const toScene = (x, y, z = 0) => new THREE.Vector3(x - H, height(x, y) + z, H - y);
  const bytes = Uint8Array.from(atob(m.coverage.first_imaged_u16_b64), (c) => c.charCodeAt(0));
  const firstImaged = new Uint16Array(bytes.buffer);
  const steps = m.meta.steps;
  const pos = m.drones.map((tr) => {
    const a = new Float32Array(steps * 3);
    for (let k = 0; k < steps; k++) {
      const v = toScene(tr.x[k], tr.y[k], tr.z[k]);
      a[3 * k] = v.x; a[3 * k + 1] = v.y; a[3 * k + 2] = v.z;
    }
    return a;
  });
  const plansBy = m.drones.map((_, i) => m.plans.filter((p) => p.drone === i));
  const sites = m.radio.sites;
  const serving = sites.filter((s) => s.serving);
  const belief0 = Math.max(...m.belief.frames[0]);
  return { ...m, W, H, height, toScene, firstImaged, pos, plansBy, sites, serving, belief0, isLink: m.meta.tier !== 'ideal' };
}

// ------------------------------------------------------------------------------------------------ ground texture
const TEX = 1200;
function buildGround(m) {
  const tn = m.terrain.n;
  const geo = new THREE.PlaneGeometry(m.W, m.W, 96, 96);
  geo.rotateX(-Math.PI / 2);
  const p = geo.attributes.position;
  for (let k = 0; k < p.count; k++) {
    const sx = p.getX(k) + m.H, sy = m.H - p.getZ(k);
    p.setY(k, m.height(sx, sy));
  }
  geo.computeVertexNormals();
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = TEX;
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  const mesh = new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ map: tex }));
  // base terrain colour (by elevation), drawn once
  const base = document.createElement('canvas');
  base.width = base.height = 300;
  const bctx = base.getContext('2d');
  const img = bctx.createImageData(300, 300);
  const relief = m.terrain.relief_m || 1;
  for (let r = 0; r < 300; r++) {
    for (let c = 0; c < 300; c++) {
      const x = (c + 0.5) * m.W / 300, y = m.W - (r + 0.5) * m.W / 300;
      const e = m.height(x, y) / relief;
      const o = 4 * (r * 300 + c);
      img.data[o] = 214 - 30 * e; img.data[o + 1] = 222 - 22 * e; img.data[o + 2] = 196 - 40 * e; img.data[o + 3] = 255;
    }
  }
  bctx.putImageData(img, 0, 0);
  const cov = document.createElement('canvas');
  cov.width = cov.height = m.coverage.n;
  const covCtx = cov.getContext('2d');
  const covImg = covCtx.createImageData(m.coverage.n, m.coverage.n);
  // the prior (static): 5 m pixels
  const prior = document.createElement('canvas');
  prior.width = prior.height = 600;
  const pctx = prior.getContext('2d');
  const pimg = pctx.createImageData(600, 600);
  for (let r = 0; r < 600; r++) {
    for (let c = 0; c < 600; c++) {
      const a = priorAt(m, (c + 0.5) * m.W / 600, m.W - (r + 0.5) * m.W / 600);
      const o = 4 * (r * 600 + c);
      pimg.data[o] = 232; pimg.data[o + 1] = 116; pimg.data[o + 2] = 59; pimg.data[o + 3] = Math.round(184 * a);
    }
  }
  pctx.putImageData(pimg, 0, 0);
  // the block grid and its names (static)
  const grid = document.createElement('canvas');
  grid.width = grid.height = TEX;
  const gctx = grid.getContext('2d');
  const px = TEX / m.W, bm = m.meta.block_m, nb = m.meta.blocks_n;
  gctx.strokeStyle = 'rgba(255,255,255,0.95)';
  gctx.lineWidth = 2;
  for (let k = 0; k <= nb; k++) {
    gctx.beginPath(); gctx.moveTo(k * bm * px, 0); gctx.lineTo(k * bm * px, TEX); gctx.stroke();
    gctx.beginPath(); gctx.moveTo(0, k * bm * px); gctx.lineTo(TEX, k * bm * px); gctx.stroke();
  }
  gctx.fillStyle = 'rgba(31,41,51,0.38)';
  gctx.font = '600 22px system-ui, sans-serif';
  for (let gx = 0; gx < nb; gx++) for (let gy = 0; gy < nb; gy++) {
    gctx.fillText(`${String.fromCharCode(65 + gx)}${gy + 1}`, gx * bm * px + 8, TEX - gy * bm * px - 10);
  }
  return { mesh, canvas, tex, base, cov, covCtx, covImg, prior, grid, lastPaint: 0 };
}

function priorAt(m, x, y) {
  const [mx, my] = m.incident.prior_mean, s = m.incident.prior_sigma_m;
  return Math.exp(-0.5 * (((x - mx) / s) ** 2 + ((y - my) / s) ** 2));
}

function paintGround(m, g, t, force) {
  const now = performance.now();
  if (!force && now - g.lastPaint < 200) return;             // at most 5 texture uploads a second while playing
  const bi = Math.min(Math.floor(t / m.belief.every_s), m.belief.frames.length - 1);
  const covT = Math.floor(t);
  const needCov = force || covT !== S.lastCovT;
  const needBelief = force || (S.layers.posterior && bi !== S.lastBeliefIdx);
  if (!needCov && !needBelief) return;
  g.lastPaint = now;
  const n = m.coverage.n;
  if (needCov) {                                   // imaged pixels: first_imaged <= t (x-major raster; canvas rows run north to south)
    const d = g.covImg.data, fi = m.firstImaged, on = S.layers.imaged;
    for (let ix = 0; ix < n; ix++) {
      for (let iy = 0; iy < n; iy++) {
        const o = 4 * ((n - 1 - iy) * n + ix);
        d[o] = 27; d[o + 1] = 153; d[o + 2] = 139; d[o + 3] = on && fi[ix * n + iy] <= covT ? 165 : 0;
      }
    }
    g.covCtx.putImageData(g.covImg, 0, 0);
    S.lastCovT = covT;
  }
  S.lastBeliefIdx = bi;
  const ctx = g.canvas.getContext('2d');
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(g.base, 0, 0, TEX, TEX);
  if (S.layers.map) {
    if (S.layers.posterior) {
      const px = TEX / m.W, bn = m.belief.n, cell = m.W / bn, fr = m.belief.frames[bi];
      for (let gx = 0; gx < bn; gx++) {
        for (let gy = 0; gy < bn; gy++) {
          ctx.fillStyle = `rgba(232,116,59,${0.75 * clamp(fr[gx * bn + gy] / m.belief0, 0, 1)})`;
          ctx.fillRect(gx * cell * px, (m.W - (gy + 1) * cell) * px, cell * px, cell * px);
        }
      }
    } else {
      ctx.drawImage(g.prior, 0, 0, TEX, TEX);
    }
  }
  ctx.drawImage(g.cov, 0, 0, TEX, TEX);
  if (S.layers.grid) ctx.drawImage(g.grid, 0, 0);
  g.tex.needsUpdate = true;
}

// ------------------------------------------------------------------------------------------------ objects
function makeDrone(color) {
  const g = new THREE.Group();
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.16, 0.42), new THREE.MeshLambertMaterial({ color }));
  g.add(body);
  const armMat = new THREE.MeshLambertMaterial({ color: '#2b2f36' });
  const rotorMat = new THREE.MeshBasicMaterial({ color: '#2b2f36', transparent: true, opacity: 0.35 });
  const rotors = [];
  for (const a of [Math.PI / 4, -Math.PI / 4]) {
    const arm = new THREE.Mesh(new THREE.BoxGeometry(1.05, 0.05, 0.07), armMat);
    arm.rotation.y = a;
    g.add(arm);
  }
  for (const [dx, dz] of [[0.37, 0.37], [-0.37, 0.37], [0.37, -0.37], [-0.37, -0.37]]) {
    const r = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.24, 0.015, 20), rotorMat);
    r.position.set(dx, 0.1, dz);
    g.add(r);
    rotors.push(r);
  }
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.62, 0.8, 32), new THREE.MeshBasicMaterial({ color: '#27ae60', side: THREE.DoubleSide }));
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = -0.12;
  g.add(ring);
  return { group: g, ring, rotors };
}

function lineOf(points, color, opts = {}) {
  const geo = new THREE.BufferGeometry().setFromPoints(points);
  const mat = opts.dashed
    ? new THREE.LineDashedMaterial({ color, dashSize: opts.dash || 18, gapSize: opts.gap || 12, transparent: true, opacity: opts.opacity ?? 1 })
    : new THREE.LineBasicMaterial({ color, transparent: true, opacity: opts.opacity ?? 1 });
  const l = new THREE.Line(geo, mat);
  if (opts.dashed) l.computeLineDistances();
  return l;
}

let G = null;   // the built scene for the current mission

function build(m) {
  disposeTree(root);
  scene.remove(root);
  root = new THREE.Group();
  scene.add(root);
  const g = { drones: [], trails: [], plans: [], plansCur: [], foot: [], stems: [], links: [], dlabels: [] };
  g.ground = buildGround(m);
  root.add(g.ground.mesh);

  // area outline
  const edge = [[0, 0], [m.W, 0], [m.W, m.W], [0, m.W], [0, 0]].map(([x, y]) => m.toScene(x, y, 1));
  root.add(lineOf(edge, '#1f2933', { opacity: 0.5 }));

  // base: pads, ground station, labels
  const [lx, ly] = m.base.lkp;
  m.base.pads.forEach(([x, y], k) => {
    const pad = new THREE.Mesh(new THREE.BoxGeometry(4, 0.25, 4), new THREE.MeshLambertMaterial({ color: '#eef1f4' }));
    pad.position.copy(m.toScene(x, y, 0.15));
    root.add(pad);
    const h = new THREE.Mesh(new THREE.RingGeometry(1.1, 1.5, 24), new THREE.MeshBasicMaterial({ color: '#1f2933', side: THREE.DoubleSide }));
    h.rotation.x = -Math.PI / 2;
    h.position.copy(m.toScene(x, y, 0.3));
    root.add(h);
    const l = label(`Pad ${k + 1}`, 'small');
    l.position.copy(m.toScene(x - 9, y, 0.5));
    root.add(l);
    g.dlabels.push(l);
  });
  const van = new THREE.Mesh(new THREE.BoxGeometry(5.5, 2.6, 2.4), new THREE.MeshLambertMaterial({ color: '#f6f7f9' }));
  van.position.copy(m.toScene(lx - 28, ly, 1.3));
  root.add(van);
  const baseLbl = label('Base at last known position: ground station (controller + detector), battery swap crew', 'small');
  baseLbl.position.copy(m.toScene(lx - 28, ly, 9));
  root.add(baseLbl);
  g.baseLbl = baseLbl;
  const baseFar = label('Base', '');
  baseFar.position.copy(m.toScene(lx, ly, 60));
  root.add(baseFar);
  g.baseFar = baseFar;

  // LTE masts
  g.masts = new THREE.Group();
  for (const s of m.sites) {
    const x = s.x, y = s.y;
    const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 1.6, s.h, 8), new THREE.MeshLambertMaterial({ color: s.serving ? '#3e4c59' : '#9aa5b1' }));
    const p = m.toScene(x, y, s.h / 2);
    if (x < -2500 || x > m.W + 2500 || y < -2500 || y > m.W + 2500) continue;
    mast.position.copy(p);
    g.masts.add(mast);
    const top = new THREE.Mesh(new THREE.BoxGeometry(4, 3, 4), new THREE.MeshLambertMaterial({ color: '#e9edf1' }));
    top.position.copy(m.toScene(x, y, s.h));
    g.masts.add(top);
    const l = label(s.serving ? 'LTE eNodeB (serving)' : 'LTE neighbour cell', 'mast');
    l.position.copy(m.toScene(x, y, s.h + 14));
    g.masts.add(l);
  }
  root.add(g.masts);

  // person
  const [px, py] = m.incident.person;
  g.person = new THREE.Group();
  const pin = new THREE.Mesh(new THREE.ConeGeometry(6, 18, 16), new THREE.MeshLambertMaterial({ color: '#8d99ae' }));
  pin.rotation.x = Math.PI;
  pin.position.copy(m.toScene(px, py, 14));
  g.person.add(pin);
  const pulse = new THREE.Mesh(new THREE.RingGeometry(10, 13, 48), new THREE.MeshBasicMaterial({ color: PERSON, transparent: true, opacity: 0.8, side: THREE.DoubleSide }));
  pulse.rotation.x = -Math.PI / 2;
  pulse.position.copy(m.toScene(px, py, 0.8));
  g.person.add(pulse);
  const pl = label('Missing person (the drones do not know where)', 'person unknown');
  pl.position.copy(m.toScene(px, py, 30));
  g.person.add(pl);
  Object.assign(g, { pin, pulse, personLbl: pl });
  root.add(g.person);

  // drones, trails, footprints, stems, plan lines, link lines
  const [fa, fl] = m.meta.footprint_m || [57.6, 32.4];
  m.drones.forEach((_, i) => {
    const c = DRONE_COLORS[i % DRONE_COLORS.length];
    const d = makeDrone(c);
    root.add(d.group);
    g.drones.push(d);
    const tg = new THREE.BufferGeometry();
    tg.setAttribute('position', new THREE.BufferAttribute(m.pos[i], 3));
    const trail = new THREE.Line(tg, new THREE.LineBasicMaterial({ color: c, transparent: true, opacity: 0.9 }));
    trail.frustumCulled = false;
    root.add(trail);
    g.trails.push(trail);
    const foot = new THREE.Mesh(new THREE.PlaneGeometry(fa, fl), new THREE.MeshBasicMaterial({ color: '#1b998b', transparent: true, opacity: 0.45, depthWrite: false, side: THREE.DoubleSide }));
    foot.rotation.x = -Math.PI / 2;
    root.add(foot);
    const fr = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(Array.from({ length: 8 }, () => new THREE.Vector3())),
      new THREE.LineBasicMaterial({ color: '#1b998b', transparent: true, opacity: 0.6 }));
    fr.frustumCulled = false;
    root.add(fr);
    g.foot.push({ plane: foot, frustum: fr, heading: 0 });
    const stem = lineOf([new THREE.Vector3(), new THREE.Vector3(0, -1, 0)], c, { dashed: true, dash: 3, gap: 3, opacity: 0.7 });
    stem.frustumCulled = false;
    root.add(stem);
    g.stems.push(stem);
    const link = lineOf([new THREE.Vector3(), new THREE.Vector3(0, 1, 0)], '#27ae60', { opacity: 0.85 });
    link.frustumCulled = false;
    root.add(link);
    g.links.push(link);
    g.plans.push(null);
    g.plansCur.push(-1);
    const dl = label(`D${i + 1}`, 'drone');
    dl.element.style.color = c;
    root.add(dl);
    g.dlabels.push(dl);
    d.label = dl;
  });
  G = g;
  paintGround(m, g.ground, 0, true);
}

// ------------------------------------------------------------------------------------------------ per-frame update
function dronePos(m, i, t) {
  const k = Math.min(Math.floor(t), m.meta.steps - 1), k1 = Math.min(k + 1, m.meta.steps - 1), f = t - k;
  const a = m.pos[i];
  return new THREE.Vector3(
    a[3 * k] + (a[3 * k1] - a[3 * k]) * f, a[3 * k + 1] + (a[3 * k1 + 1] - a[3 * k + 1]) * f, a[3 * k + 2] + (a[3 * k1 + 2] - a[3 * k + 2]) * f);
}

function update(m, t, dtReal) {
  const k = Math.min(Math.floor(t), m.meta.steps - 1);
  const ph = m.meta.phases;
  const camDist = camera.position.length();
  paintGround(m, G.ground, t, false);
  m.drones.forEach((tr, i) => {
    const d = G.drones[i];
    const p = dronePos(m, i, t);
    const phase = ph[tr.phase[k]];
    d.group.position.copy(p);
    const dist = camera.position.distanceTo(p);
    const s = clamp(dist / 38, 1, 80);
    d.group.scale.setScalar(s);
    d.ring.material.color.set(PHASES[phase][1]);
    const spinning = phase !== 'wait' && phase !== 'swap' && phase !== 'queued' && phase !== 'parked' && phase !== 'crashed';
    d.rotors.forEach((r) => { r.visible = true; r.material.opacity = spinning ? 0.18 : 0.6; r.rotation.y += spinning ? dtReal * 40 : 0; });
    // heading from motion
    const kb = Math.max(k - 2, 0), ka = Math.min(k + 2, m.meta.steps - 1);
    const dx = tr.x[ka] - tr.x[kb], dy = tr.y[ka] - tr.y[kb];
    const fp = G.foot[i];
    if (Math.hypot(dx, dy) > 3) fp.heading = Math.atan2(dy, dx);
    d.group.rotation.y = fp.heading;
    // trail
    const span = S.layers.trails ? 600 : 0;
    const st = Math.max(0, k - span);
    G.trails[i].geometry.setDrawRange(st, Math.max(0, k - st + 1));
    G.trails[i].visible = S.layers.trails;
    // stem to ground
    const sx = tr.x[k], sy = tr.y[k];
    const ground = m.toScene(sx, sy, 0);
    const stem = G.stems[i];
    stem.geometry.setFromPoints([p, new THREE.Vector3(p.x, ground.y, p.z)]);
    stem.computeLineDistances();
    stem.visible = tr.z[k] > 3;
    // camera footprint and frustum
    const imaging = AIRBORNE.has(phase) && tr.z[k] > 100 && S.layers.footprints;
    fp.plane.visible = fp.frustum.visible = imaging;
    if (imaging) {
      fp.plane.position.set(p.x, ground.y + 0.6, p.z);
      fp.plane.rotation.set(-Math.PI / 2, 0, fp.heading + Math.PI / 2);
      const [fa, fl] = m.meta.footprint_m || [57.6, 32.4];
      const ux = Math.cos(fp.heading), uy = Math.sin(fp.heading);
      const corners = [[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([a, b]) => {
        const ox = (b * fa / 2) * -uy + (a * fl / 2) * ux, oy = (b * fa / 2) * ux + (a * fl / 2) * uy;
        return m.toScene(sx + ox, sy + oy, 0.6);
      });
      const pts = [];
      corners.forEach((c) => { pts.push(p.clone(), c); });
      fp.frustum.geometry.setFromPoints(pts);
    }
    // planned sweep
    const cell = tr.cell[k];
    const plans = m.plansBy[i];
    let plan = null;
    if (cell >= 0) for (let j = plans.length - 1; j >= 0; j--) { if (plans[j].t <= k && plans[j].cell === cell) { plan = plans[j]; break; } }
    const planKey = plan ? plan.t : -1;
    if (planKey !== G.plansCur[i]) {
      if (G.plans[i]) { root.remove(G.plans[i]); G.plans[i].geometry.dispose(); G.plans[i].material.dispose(); G.plans[i] = null; }
      if (plan) {
        const pts = plan.path.map(([x, y]) => m.toScene(x, y, m.meta.altitude_m));
        G.plans[i] = lineOf(pts, DRONE_COLORS[i % DRONE_COLORS.length], { dashed: true, dash: 14, gap: 10, opacity: 0.75 });
        root.add(G.plans[i]);
      }
      G.plansCur[i] = planKey;
    }
    if (G.plans[i]) G.plans[i].visible = S.layers.plans;
    // LTE link to the nearest serving mast
    const link = G.links[i];
    const ch = (m.link[i] || '')[k] || '.';
    link.visible = S.layers.links && m.isLink && ch !== '.';
    if (link.visible) {
      let best = null, bd = Infinity;
      for (const sv of m.serving) { const dd = Math.hypot(sv.x - sx, sv.y - sy); if (dd < bd) { bd = dd; best = sv; } }
      link.geometry.setFromPoints([p, m.toScene(best.x, best.y, best.h)]);
      link.material.color.set(LINK_COLORS[ch] || '#27ae60');
    }
    d.label.position.set(p.x, p.y + 2.2 * s, p.z);
    d.label.visible = camDist < 9000;
  });
  // person
  const sm = m.summary;
  const found = sm.found && sm.found_s <= t;
  G.person.visible = found || S.layers.person;
  G.pin.material.color.set(found ? PERSON : '#8d99ae');
  G.pulse.visible = found;
  if (found) {
    const u = (performance.now() / 900) % 1;
    G.pulse.scale.setScalar(1 + 2.2 * u);
    G.pulse.material.opacity = 0.8 * (1 - u);
    G.personLbl.element.textContent = `Person found at ${mmss(sm.found_s)}`;
    G.personLbl.element.className = 'lbl person';
  } else {
    G.personLbl.element.textContent = 'Missing person (the drones do not know where)';
    G.personLbl.element.className = 'lbl person unknown';
  }
  G.masts.visible = S.layers.masts;
  const nearBase = camera.position.distanceTo(m.toScene(...m.base.lkp, 0)) < 700;
  G.baseLbl.visible = nearBase;
  G.baseFar.visible = !nearBase;
  G.dlabels.forEach((l) => { if (l.element.classList.contains('small')) l.visible = nearBase; });
}

// ------------------------------------------------------------------------------------------------ camera presets
function camPreset(name) {
  const m = S.m;
  const [lx, ly] = m.base.lkp;
  if (name === 'overview') return { pos: m.toScene(m.W * 0.5, -m.W * 0.42, 2900), target: m.toScene(m.W * 0.5, m.W * 0.47, 0) };
  if (name === 'top') return { pos: m.toScene(m.W * 0.5, m.W * 0.5 - 1, 4600), target: m.toScene(m.W * 0.5, m.W * 0.5, 0) };
  return { pos: m.toScene(lx + 55, ly - 125, 75), target: m.toScene(lx - 4, ly, 22) };
}
function setCam(name, instant = false) {
  S.follow = -1;
  const p = camPreset(name);
  tweenTo(p.pos, p.target, instant ? 0 : 1300);
  markCams(name);
  renderDroneCards(true);
}
function tweenTo(pos, target, ms) {
  if (ms <= 0) { camera.position.copy(pos); controls.target.copy(target); controls.update(); S.tween = null; return; }
  S.tween = { p0: camera.position.clone(), t0: controls.target.clone(), p1: pos.clone(), t1: target.clone(), start: performance.now(), ms };
}
function stepTween() {
  const tw = S.tween;
  if (!tw) return;
  const u = clamp((performance.now() - tw.start) / tw.ms, 0, 1), e = u * u * (3 - 2 * u);
  camera.position.lerpVectors(tw.p0, tw.p1, e);
  controls.target.lerpVectors(tw.t0, tw.t1, e);
  if (u >= 1) S.tween = null;
}
function follow(i) {
  if (i >= S.m.drones.length) return;
  S.follow = i;
  S.userMoved = true;
  const p = dronePos(S.m, i, S.t);
  const off = new THREE.Vector3(140, 110, 220);
  tweenTo(p.clone().add(off), p, 900);
  markCams(`d${i}`);
  renderDroneCards(true);
}
function markCams(key) {
  document.querySelectorAll('.cams button').forEach((b) => b.classList.toggle('active', b.dataset.cam === key));
}

// ------------------------------------------------------------------------------------------------ HUD
function renderDroneCards(force = false) {
  const m = S.m, k = Math.min(Math.floor(S.t), m.meta.steps - 1), ph = m.meta.phases;
  const box = $('drones');
  if (force || box.childElementCount !== m.drones.length) {
    box.innerHTML = '';
    m.drones.forEach((_, i) => {
      const el = document.createElement('div');
      el.className = 'drone';
      el.innerHTML = `<div class="head"><span class="dot" style="background:${DRONE_COLORS[i]}"></span>Drone ${i + 1}<span class="meta"></span></div>
        <div class="phase"><span class="chip"></span><span class="ptxt"></span></div>
        <div class="bar"><i></i></div><div class="batt"><span class="bp"></span><span class="sortie"></span></div>`;
      el.addEventListener('click', () => (S.follow === i ? setCam('overview') : follow(i)));
      el.title = 'Click to follow this drone';
      box.appendChild(el);
    });
  }
  [...box.children].forEach((el, i) => {
    const tr = m.drones[i];
    const phase = ph[tr.phase[k]];
    const bat = tr.bat[k];
    el.classList.toggle('following', S.follow === i);
    el.querySelector('.chip').style.background = PHASES[phase][1];
    el.querySelector('.ptxt').textContent = PHASES[phase][0];
    const bar = el.querySelector('.bar');
    bar.querySelector('i').style.width = `${bat}%`;
    bar.classList.toggle('low', bat < 30 && bat >= 10);
    bar.classList.toggle('empty', bat < 10);
    el.querySelector('.bp').textContent = phase === 'swap' ? 'battery out (swapping)' : `battery ${bat} %`;
    const sorties = m.events.filter((e) => e.kind === 'launch' && e.drone === i && e.t <= k).length;
    el.querySelector('.sortie').textContent = sorties ? `sortie ${sorties}` : 'not launched';
    const cell = tr.cell[k];
    el.querySelector('.meta').textContent = cell >= 0
      ? `block ${String.fromCharCode(65 + Math.floor(cell / m.meta.blocks_n))}${(cell % m.meta.blocks_n) + 1}`
      : (m.meta.controller === 'lawnmower' && AIRBORNE.has(phase) ? `band ${i + 1}` : '');
  });
}

function renderStats() {
  const m = S.m, t = S.t;
  const bi = Math.min(Math.floor(t / m.belief.every_s), m.series.coverage.length - 1);
  $('s-time').textContent = `${mmss(t)}`;
  $('clock').textContent = `${mmss(t)} / ${mmss(m.meta.steps - 1)}`;
  $('s-cov').textContent = `${(100 * m.series.coverage[bi]).toFixed(1)} %`;
  const sm = m.summary, found = sm.found && sm.found_s <= t;
  $('s-found').textContent = found ? `found at ${mmss(sm.found_s)}` : 'searching';
  $('s-found').classList.toggle('found', found);
  const cap = m.series.frames_captured[bi], dec = m.series.frames_decoded[bi];
  $('s-frames').textContent = !m.isLink ? 'ideal link' : cap ? `${(100 * dec / cap).toFixed(0)} %` : '-';
}

const LOG_SKIP = new Set(['airborne', 'ready']);
function renderLog() {
  const m = S.m, k = Math.floor(S.t);
  const shown = m.events.filter((e) => e.t <= k && !LOG_SKIP.has(e.kind));
  const key = `${m.meta.cell}:${m.meta.controller}:${m.meta.episode}:${shown.length}`;
  if (key === S.lastLogKey) return;
  S.lastLogKey = key;
  const ol = $('log-list');
  ol.innerHTML = '';
  shown.slice(-60).reverse().forEach((e) => {
    const li = document.createElement('li');
    li.className = e.kind;
    const c = e.drone == null ? '#1f2933' : DRONE_COLORS[e.drone];
    li.innerHTML = `<span class="t">${mmss(e.t)}</span><span class="d" style="background:${e.kind === 'found' ? PERSON : c}"></span><span></span>`;
    li.lastChild.textContent = e.text;
    li.addEventListener('click', () => seek(Math.max(0, e.t - 8)));
    ol.appendChild(li);
  });
}

function renderLegend() {
  const used = new Set(S.m.drones.flatMap((tr) => tr.phase.map((p) => S.m.meta.phases[p])));
  const items = Object.entries(PHASES).filter(([k]) => used.has(k)).map(([, [l, c]]) => `<div class="item"><span class="sw" style="background:${c}"></span>${l}</div>`);
  $('legend').innerHTML = `<div class="title">Drone phase (ring under each drone)</div>${items.join('')}
    <div class="title">Ground</div>
    <div class="item"><span class="sw" style="background:#e8743b"></span>Probability map</div>
    <div class="item"><span class="sw" style="background:#1b998b"></span>Imaged area</div>
    ${S.m.isLink ? `<div class="title">LTE link (camera frames)</div>
    <div class="item"><span class="sw" style="background:#27ae60"></span>Delivered</div>
    <div class="item"><span class="sw" style="background:#eb5757"></span>Lost</div>
    <div class="item"><span class="sw" style="background:#f2c94c"></span>Held back (congestion)</div>` : ''}`;
}

// timeline: one phase strip per drone + event ticks; click or drag to seek
function drawScrub() {
  const m = S.m;
  if (!m) return;
  const cv = $('scrub-canvas');
  const dpr = Math.min(window.devicePixelRatio, 2);
  const w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  const ctx = cv.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);
  const T = m.meta.steps, n = m.drones.length;
  const top = 12, rowH = Math.max(4, Math.min(9, (h - top - 4) / n - 2));
  m.drones.forEach((tr, i) => {
    let s = 0;
    for (let k = 1; k <= T; k++) {
      if (k === T || tr.phase[k] !== tr.phase[s]) {
        ctx.fillStyle = PHASES[m.meta.phases[tr.phase[s]]][1];
        ctx.fillRect((s / T) * w, top + i * (rowH + 2), Math.max(((k - s) / T) * w, 0.6), rowH);
        s = k;
      }
    }
  });
  for (const e of m.events) {
    if (e.kind !== 'found' && e.kind !== 'overlap') continue;
    ctx.fillStyle = e.kind === 'found' ? PERSON : '#b06a00';
    const x = (e.t / T) * w;
    ctx.fillRect(x - 1, 0, 2, h);
    if (e.kind === 'found') {
      ctx.font = '600 10px system-ui';
      const tx = Math.min(x + 3, w - 70), label = `found ${mmss(e.t)}`;
      ctx.fillStyle = '#ffffff'; ctx.fillRect(tx - 1, 0, ctx.measureText(label).width + 3, 11);
      ctx.fillStyle = PERSON; ctx.fillText(label, tx, 9);
    }
  }
  ctx.fillStyle = '#5f6b7a';
  ctx.font = '10px system-ui';
  const fx = m.summary.found ? (m.summary.found_s / T) * w : -999;
  for (let mnt = 10; mnt * 60 < T; mnt += 10) {
    const x = (mnt * 60 / T) * w;
    if (Math.abs(x - fx) > 75) ctx.fillText(`${mnt} min`, x + 2, 9);
  }
}
function placePlayhead() {
  const cv = $('scrub-canvas');
  $('playhead').style.left = `${(S.t / (S.m.meta.steps - 1)) * cv.clientWidth}px`;
}
function seek(t) {
  S.t = clamp(t, 0, S.m.meta.steps - 1);
  S.lastLogKey = '';
  paintGround(S.m, G.ground, S.t, true);
}

// ------------------------------------------------------------------------------------------------ controls wiring
function setupUI() {
  const sp = $('speeds');
  SPEEDS.forEach((v) => {
    const b = document.createElement('button');
    b.textContent = `${v}x`;
    b.title = `${v} simulated seconds per second`;
    b.addEventListener('click', () => { S.speed = v; [...sp.children].forEach((c) => c.classList.toggle('active', c === b)); });
    if (v === S.speed) b.classList.add('active');
    sp.appendChild(b);
  });
  $('play').addEventListener('click', togglePlay);
  document.querySelectorAll('.cams button[data-cam]').forEach((b) => b.addEventListener('click', () => { S.userMoved = true; setCam(b.dataset.cam); }));
  const ll = $('layer-list');
  let group = '';
  for (const [key, text, , grp] of LAYERS) {
    if (grp !== group) { group = grp; const gd = document.createElement('div'); gd.className = 'group'; gd.textContent = grp; ll.appendChild(gd); }
    const lab = document.createElement('label');
    lab.innerHTML = `<input type="checkbox" ${S.layers[key] ? 'checked' : ''}> <span></span>`;
    lab.lastChild.textContent = text;
    lab.firstChild.addEventListener('change', (ev) => { S.layers[key] = ev.target.checked; paintGround(S.m, G.ground, S.t, true); });
    ll.appendChild(lab);
  }
  const scrub = $('scrub');
  let dragging = false;
  const at = (ev) => { const r = scrub.getBoundingClientRect(); seek(((ev.clientX - r.left) / r.width) * (S.m.meta.steps - 1)); };
  scrub.addEventListener('pointerdown', (ev) => { dragging = true; scrub.setPointerCapture(ev.pointerId); at(ev); });
  scrub.addEventListener('pointermove', (ev) => { if (dragging) at(ev); });
  scrub.addEventListener('pointerup', () => { dragging = false; });
  $('about-btn').addEventListener('click', () => $('about').classList.remove('hidden'));
  $('about-close').addEventListener('click', () => $('about').classList.add('hidden'));
  $('about').addEventListener('click', (ev) => { if (ev.target.id === 'about') $('about').classList.add('hidden'); });
  window.addEventListener('keydown', (ev) => {
    if (ev.target.tagName === 'SELECT' || ev.target.tagName === 'INPUT') return;
    if (ev.key === ' ') { ev.preventDefault(); togglePlay(); }
    else if (ev.key === 'ArrowRight') seek(S.t + 30);
    else if (ev.key === 'ArrowLeft') seek(S.t - 30);
    else if (ev.key === 'o' || ev.key === 'O') { S.userMoved = true; setCam('overview'); }
    else if (ev.key === 'b' || ev.key === 'B') { S.userMoved = true; setCam('base'); }
    else if (ev.key === 't' || ev.key === 'T') { S.userMoved = true; setCam('top'); }
    else if (ev.key === 'Escape') $('about').classList.add('hidden');
    else if (/^[1-6]$/.test(ev.key)) follow(Number(ev.key) - 1);
  });
  $('mission').addEventListener('change', (ev) => loadMission(ev.target.value, { t: S.t, keepCam: true }));
}
function togglePlay() {
  S.playing = !S.playing;
  $('play').textContent = S.playing ? 'Pause' : 'Play';
}

// ------------------------------------------------------------------------------------------------ loading
async function loadMission(file, opts = {}) {
  $('loading').classList.remove('hidden');
  const res = await fetch(`missions/${file}`);
  if (!res.ok) throw new Error(`could not load missions/${file} (${res.status})`);
  const m = prepare(await res.json());
  S.m = m;
  S.lastCovT = -1; S.lastBeliefIdx = -1; S.lastLogKey = '';
  build(m);
  const entry = S.list.find((e) => e.file === file);
  $('mission').value = file;
  $('mission-sub').textContent = entry ? entry.subtitle : m.meta.title;
  const fb = $('follow-buttons');
  fb.innerHTML = '';
  m.drones.forEach((_, i) => {
    const b = document.createElement('button');
    b.dataset.cam = `d${i}`;
    b.textContent = `Drone ${i + 1}`;
    b.style.borderBottom = `3px solid ${DRONE_COLORS[i]}`;
    b.title = `Follow drone ${i + 1} (${i + 1})`;
    b.addEventListener('click', () => follow(i));
    fb.appendChild(b);
  });
  seek(opts.t ?? 0);
  if (!opts.keepCam) setCam(opts.cam || 'base', true);
  renderLegend();
  renderDroneCards(true);
  drawScrub();
  $('loading').classList.add('hidden');
  const u = new URL(location.href);
  u.searchParams.set('m', file.replace(/\.json$/, ''));
  history.replaceState(null, '', u);
}

// A small scripting hook (used to record the README animation; handy for embedding): window.sarViewer.seek(600) etc.
window.sarViewer = {
  seek: (t) => seek(t),
  pause: () => { if (S.playing) togglePlay(); },
  play: () => { if (!S.playing) togglePlay(); },
  camera: (name) => { S.userMoved = true; setCam(name, true); },
  follow: (i) => follow(i),
  view: (pos, target) => { S.userMoved = true; S.follow = -1; tweenTo(S.m.toScene(...pos), S.m.toScene(...target), 0); },
  render: () => tick(0),                     // draw one frame now (with ?capture=1 nothing else draws)
  state: S,
};

async function main() {
  if (params.get('hud') === 'min') document.body.classList.add('hud-min');
  setupUI();
  resize();
  try {
    const idx = await (await fetch('missions/index.json')).json();
    S.list = idx.missions;
    const sel = $('mission');
    for (const e of S.list) {
      const o = document.createElement('option');
      o.value = e.file;
      o.textContent = e.title;
      sel.appendChild(o);
    }
    const want = params.get('m');
    const file = (want && S.list.find((e) => e.file === `${want}.json`)?.file) || S.list[0].file;
    if (params.get('speed') && SPEEDS.includes(Number(params.get('speed')))) {
      S.speed = Number(params.get('speed'));
      [...$('speeds').children].forEach((c) => c.classList.toggle('active', c.textContent === `${S.speed}x`));
    }
    const cam = params.get('cam');
    if (cam) S.userMoved = true;
    await loadMission(file, { t: Number(params.get('t') || 0), cam: cam || 'base' });
    if (params.get('play') === '0') togglePlay();
  } catch (err) {
    $('loading').textContent = `Could not load the mission data: ${err.message}. Serve the docs/ folder over HTTP (python -m http.server -d docs).`;
    console.error(err);
    return;
  }
  let last = performance.now();
  function frame(now) {
    const dt = Math.min((now - last) / 1000, 0.1);
    last = now;
    tick(dt);
    requestAnimationFrame(frame);
  }
  if (!CAPTURE) requestAnimationFrame(frame);
}

function tick(dt) {
  const m = S.m;
  if (S.playing) {
    S.t += dt * S.speed;
    if (S.t >= m.meta.steps - 1) { S.t = m.meta.steps - 1; togglePlay(); }
  }
  if (!S.userMoved && !S.autoOverviewDone && S.t > 150) { S.autoOverviewDone = true; setCam('overview'); }
  if (S.follow >= 0 && !S.tween) {
    const p = dronePos(m, S.follow, S.t);
    const delta = p.clone().sub(controls.target);
    controls.target.add(delta);
    camera.position.add(delta);
  }
  stepTween();
  controls.update();
  update(m, S.t, dt);
  renderStats();
  renderDroneCards();
  renderLog();
  placePlayhead();
  renderer.render(scene, camera);
  labels.render(scene, camera);
}

main();
