// 3D cutaway of the bathroom and landing wall, rebuilt from the two photos. Units are metres.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { SYSTEMS, PATHS, flowOf, cisternLevel } from './data.js';

// ---------- procedural surfaces ----------
function canvasTex(w, h, paint, repeat) {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  paint(c.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = 8;
  if (repeat) t.repeat.set(repeat[0], repeat[1]);
  return t;
}
const jitter = (base, amt) => {
  const v = Math.round(base + (Math.random() - 0.5) * amt);
  return `rgb(${v},${v},${v - 3})`;
};
function herringbone(g, w) {
  const k = 3, n = 2 * k, s = w / n, gr = 2.5;
  g.fillStyle = '#b9bbb6'; g.fillRect(0, 0, w, w);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const d = (((x - y) % n) + n) % n;
    let l = 0, r = 0, t = 0, b = 0;
    if (d < k) { t = b = gr; if (d === 0) l = gr; if (d === k - 1) r = gr; }
    else { l = r = gr; if (d - k === k - 1) t = gr; if (d - k === 0) b = gr; }
    g.fillStyle = jitter(243, 8);
    g.fillRect(x * s + l / 2, y * s + t / 2, s - (l + r) / 2 + 0.6, s - (t + b) / 2 + 0.6);
  }
}
function stackTiles(g, w, h) {
  g.fillStyle = '#c3c5c0'; g.fillRect(0, 0, w, h);
  for (let i = 0; i < 4; i++) { g.fillStyle = jitter(244, 7); g.fillRect(i * w / 4 + 1.5, 1.5, w / 4 - 3, h - 3); }
}
function scales(g, w, h) {
  g.fillStyle = '#eef0ea'; g.fillRect(0, 0, w, h);
  const r = w / 4;
  for (let row = 3; row >= -1; row--) for (let i = -1; i < 3; i++) {
    const cx = i * 2 * r + (row % 2 ? r : 0) + r, cy = h - row * r * 1.05;
    const gd = g.createRadialGradient(cx - r * 0.3, cy - r * 0.9, 2, cx, cy - r * 0.5, r * 1.3);
    gd.addColorStop(0, '#2f8a56'); gd.addColorStop(0.5, '#135c33'); gd.addColorStop(1, '#0a3a20');
    g.fillStyle = gd;
    g.beginPath(); g.ellipse(cx, cy - r * 0.55, r - 3, r * 1.25, 0, Math.PI, 0); g.lineTo(cx + r - 3, cy + r); g.lineTo(cx - r + 3, cy + r); g.fill();
    g.strokeStyle = '#eef0ea'; g.lineWidth = 3; g.stroke();
  }
}
function rug(g, w, h) {
  const cols = ['#f1ead8', '#2f6f58', '#8fc4b2', '#1e4f3d', '#cfe5da', '#3f8a70'];
  const bands = 8, bh = h / bands, r = w / 8;
  for (let b = 0; b < bands; b++) {
    g.fillStyle = cols[(b + 1) % cols.length]; g.fillRect(0, b * bh, w, bh + 1);
    g.fillStyle = cols[b % cols.length];
    for (let i = 0; i < 4; i++) { g.beginPath(); g.arc(i * 2 * r + r, b * bh, r, 0, Math.PI); g.fill(); }
  }
  g.globalAlpha = 0.12;
  for (let y = 0; y < h; y += 3) { g.fillStyle = y % 6 ? '#000' : '#fff'; g.fillRect(0, y, w, 1); }
}
function marble(g, w, h) {
  g.fillStyle = '#f1f0ec'; g.fillRect(0, 0, w, h);
  g.filter = 'blur(3px)';
  for (let i = 0; i < 16; i++) {
    g.strokeStyle = `rgba(120,124,132,${0.08 + Math.random() * 0.2})`; g.lineWidth = 1 + Math.random() * 4;
    g.beginPath(); let x = Math.random() * w, y = 0; g.moveTo(x, y);
    while (y < h) { x += (Math.random() - 0.4) * 60; y += 30 + Math.random() * 40; g.lineTo(x, y); }
    g.stroke();
  }
}
function frosted(g, w, h) {
  const gd = g.createLinearGradient(0, 0, 0, h);
  gd.addColorStop(0, '#f6c9a8'); gd.addColorStop(0.45, '#f7e39a'); gd.addColorStop(1, '#f3e7a0');
  g.fillStyle = gd; g.fillRect(0, 0, w, h);
  for (let i = 0; i < 5000; i++) {
    g.fillStyle = `rgba(255,255,255,${Math.random() * 0.25})`;
    g.fillRect(Math.random() * w, Math.random() * h, 2, 2);
  }
}

export function createModel(host, getState, onPick) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  host.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const bgSolid = new THREE.Color('#dfe5e2'), bgXray = new THREE.Color('#081424');
  scene.background = bgSolid.clone();
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

  const camera = new THREE.PerspectiveCamera(38, 4 / 3, 0.1, 60);
  camera.position.set(-2.5, 5.7, 6.5);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(1.15, 0.7, 2.2);
  controls.enableDamping = true;
  controls.minDistance = 2.2; controls.maxDistance = 13;
  controls.maxPolarAngle = Math.PI * 0.56;
  controls.update();

  // Light: low warm sun through the frosted sash, as in the photos
  scene.add(new THREE.HemisphereLight('#f4f7ff', '#6f7466', 0.55));
  const sun = new THREE.DirectionalLight('#ffe2b0', 2.6);
  sun.position.set(-0.6, 3.6, -3.4); sun.target.position.set(1.4, 0, 2.2);
  sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.02;
  Object.assign(sun.shadow.camera, { left: -3.5, right: 3.5, top: 4, bottom: -3, near: 0.5, far: 12 });
  scene.add(sun, sun.target);
  const lamp = new THREE.PointLight('#ffd9a0', 0, 5, 2); lamp.position.set(1.15, 2.12, 1.7); scene.add(lamp);

  // ---------- materials ----------
  const shell = []; // surfaces that turn to glass in X-ray
  const M = (o, isShell = true) => { const m = new THREE.MeshStandardMaterial(o); if (isShell) shell.push(m); return m; };
  const ceramic = () => new THREE.MeshPhysicalMaterial({ color: '#f6f5f0', roughness: 0.16, clearcoat: 1, clearcoatRoughness: 0.08 });
  const wallBlue = M({ color: '#c9d6d2', roughness: 0.9 });
  const wallLanding = M({ color: '#cfc98c', roughness: 0.92 });
  const white = M({ color: '#f1eee4', roughness: 0.55 });
  const floorGreen = M({ color: '#1d4a44', roughness: 0.42 });
  const landingFloor = M({ color: '#9c8a6c', roughness: 0.95 });
  const tileStack = M({ map: canvasTex(256, 256, stackTiles, [7, 2.6]), roughness: 0.2 });
  const tileHerr = M({ map: canvasTex(384, 384, herringbone), roughness: 0.22 });
  tileHerr.map.rotation = Math.PI / 4; tileHerr.map.repeat.set(4.4, 1.75);
  const tileScale = M({ map: canvasTex(256, 256, scales, [14, 1]), roughness: 0.12 });
  const marbleM = M({ map: canvasTex(512, 256, marble, [3, 1]), roughness: 0.25 });
  const chrome = new THREE.MeshStandardMaterial({ color: '#dfe3e6', metalness: 1, roughness: 0.12 });
  const wood = new THREE.MeshStandardMaterial({ color: '#4d3323', roughness: 0.7 });
  const glassM = new THREE.MeshPhysicalMaterial({ color: '#e9f4f1', roughness: 0.04, transmission: 0.96, thickness: 0.01, transparent: true, opacity: 0.35 });

  const add = (geo, mat, x, y, z, o = {}) => {
    const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z);
    if (o.rot) m.rotation.set(...o.rot);
    if (o.scale) m.scale.set(...o.scale);
    m.castShadow = o.cast !== false; m.receiveShadow = true;
    if (o.comp) m.userData.comp = o.comp;
    scene.add(m); return m;
  };
  const box = (w, h, d) => new THREE.BoxGeometry(w, h, d);
  const plane = (w, h) => new THREE.PlaneGeometry(w, h);
  const cyl = (r1, r2, h, s = 32) => new THREE.CylinderGeometry(r1, r2, h, s);

  // Room: x 0..2.3 wide, z 0..3.3 long, 2.6 high. Window wall at z = 0. Landing beyond z = 3.42.
  const RW = 2.3, RL = 3.3, RH = 2.6;
  add(box(RW + 0.12, 0.3, RL), floorGreen, RW / 2 + 0.06 - 0.06, -0.15, RL / 2);
  add(box(RW + 0.12, 0.3, 1.1), landingFloor, RW / 2, -0.15, RL + 0.12 + 0.55);
  add(plane(RW, RH), wallBlue, RW / 2, RH / 2, 0, { cast: false });                       // window wall
  add(plane(RL, RH), tileStack, 0, RH / 2, RL / 2, { rot: [0, Math.PI / 2, 0], cast: false }); // bath wall
  add(plane(RL, RH), wallBlue, RW, RH / 2, RL / 2, { rot: [0, -Math.PI / 2, 0], cast: false }); // basin wall
  add(plane(1.1, RH), wallLanding, RW, RH / 2, RL + 0.12 + 0.55, { rot: [0, -Math.PI / 2, 0], cast: false });
  add(plane(RW, RL), white, RW / 2, RH, RL / 2, { rot: [Math.PI / 2, 0, 0], cast: false }); // ceiling, seen from inside only
  // End wall with the doorway (x 0.3..1.1)
  const endWall = (x0, x1, y0, y1) => {
    const m = add(box(x1 - x0, y1 - y0, 0.12), [wallBlue, wallBlue, wallBlue, wallBlue, wallLanding, wallBlue],
      (x0 + x1) / 2, (y0 + y1) / 2, RL + 0.06);
    return m;
  };
  endWall(0, 0.3, 0, RH); endWall(0.3, 1.1, 2.02, RH); endWall(1.1, RW, 0, RH);
  // Architrave, door leaf opened inward, skirting
  add(box(0.09, 2.08, 0.16), white, 0.3, 1.04, RL + 0.06);
  add(box(0.09, 2.08, 0.16), white, 1.1, 1.04, RL + 0.06);
  add(box(0.89, 0.09, 0.16), white, 0.7, 2.06, RL + 0.06);
  add(box(0.04, 1.98, 0.76), white, 1.05, 0.99, RL - 0.4);
  add(new THREE.SphereGeometry(0.028, 16, 12), M({ color: '#3d6fb0', roughness: 0.2 }, false), 1.01, 1.0, RL - 0.72);
  add(box(1.2, 0.2, 0.02), white, 1.7, 0.1, RL + 0.13);
  add(box(RW, 0.2, 0.02), white, RW / 2, 0.1, 0.01);

  // Sash window
  const winTex = canvasTex(256, 384, frosted);
  const glow = new THREE.MeshStandardMaterial({ map: winTex, emissive: '#ffffff', emissiveMap: winTex, emissiveIntensity: 1.25, roughness: 0.6 });
  add(plane(0.98, 1.5), glow, 0.95, 1.7, 0.012, { cast: false });
  [[0.95, 2.47, 1.1, 0.07], [0.95, 0.94, 1.14, 0.06], [0.95, 1.7, 1.0, 0.05]].forEach(([x, y, w, h]) => add(box(w, h, 0.07), white, x, y, 0.035));
  [0.43, 1.47].forEach(x => add(box(0.07, 1.56, 0.07), white, x, 1.7, 0.035));
  add(box(0.03, 1.5, 0.04), white, 0.95, 1.7, 0.03);
  add(box(1.22, 0.04, 0.2), white, 0.95, 0.92, 0.1);
  // Pots on the sill
  [[0.6, 0.05, '#b06a4c'], [0.78, 0.055, '#b9cdb6'], [1.03, 0.1, '#8d8a78']].forEach(([x, r, c]) => {
    add(cyl(r, r * 0.85, r * 1.9), M({ color: c, roughness: 0.8 }, false), x, 0.94 + r * 0.95, 0.11);
    add(new THREE.IcosahedronGeometry(r * 1.05, 1), M({ color: '#4d8a4a', roughness: 0.8, flatShading: true }, false), x, 0.94 + r * 2.4, 0.11);
  });

  // Tiled boxing along the basin wall, marble shelf, scallop splashback
  const BX = 2.08, BH = 0.95, BL = 2.5;
  add(box(RW - BX, BH, BL), tileHerr, (BX + RW) / 2, BH / 2, BL / 2);
  add(box(RW - BX + 0.03, 0.03, BL + 0.02), marbleM, (BX + RW) / 2 - 0.015, BH + 0.015, BL / 2);
  add(plane(BL, 0.24), tileScale, RW - 0.004, BH + 0.15, BL / 2, { rot: [0, -Math.PI / 2, 0], cast: false });
  const hatch = add(box(0.012, 0.34, 0.3), tileHerr, BX - 0.004, 0.36, 1.5, { comp: 'panel' });
  add(new THREE.TorusGeometry(0.22, 0.006, 6, 4), chrome, BX - 0.012, 0.36, 1.5, { rot: [0, Math.PI / 2, 0] }).rotation.z = Math.PI / 4;

  // WC, back to the boxing, facing across the room
  const cer = ceramic();
  add(cyl(0.2, 0.15, 0.4, 40), cer, 1.74, 0.2, 0.45, { scale: [1.28, 1, 0.95], comp: 'wc' });
  add(box(0.24, 0.4, 0.33), cer, 1.97, 0.2, 0.45, { comp: 'wc' });
  add(new THREE.TorusGeometry(0.17, 0.035, 14, 44), cer, 1.74, 0.41, 0.45, { rot: [Math.PI / 2, 0, 0], scale: [1.3, 1, 1], comp: 'wc' });
  add(cyl(0.17, 0.17, 0.02, 40), M({ color: '#b9c7c9', roughness: 0.05 }, false), 1.74, 0.34, 0.45, { scale: [1.25, 1, 0.95] });
  add(cyl(0.21, 0.21, 0.03, 40), cer, 2.05, 0.65, 0.45, { rot: [0, 0, Math.PI / 2 - 0.12], scale: [1.15, 1, 1], comp: 'wc' });
  add(cyl(0.012, 0.012, 0.05, 12), chrome, BX - 0.02, 0.8, 0.72, { rot: [0, 0, Math.PI / 2] });

  // Basin with taps
  add(box(0.44, 0.17, 0.58), cer, 1.86, 0.81, 1.5, { comp: 'basin' });
  add(new THREE.SphereGeometry(0.2, 32, 16, 0, 7, Math.PI / 2, Math.PI / 2), M({ color: '#e8e6dc', roughness: 0.2, side: THREE.DoubleSide }, false),
    1.83, 0.9, 1.5, { scale: [0.82, 0.55, 1.15], cast: false });
  [1.38, 1.62].forEach(z => { add(cyl(0.014, 0.014, 0.1, 12), chrome, 2.02, 0.94, z); add(cyl(0.011, 0.011, 0.1, 12), chrome, 1.98, 0.98, z, { rot: [0, 0, Math.PI / 2] }); });

  // Bath, glass screen, shower
  add(box(0.72, 0.56, 1.7), cer, 0.36, 0.28, 1.6, { comp: 'bath' });
  add(box(0.6, 0.02, 1.56), M({ color: '#dfe6e6', roughness: 0.15 }, false), 0.36, 0.553, 1.6, { cast: false });
  add(box(0.012, 1.45, 0.85), glassM, 0.71, 1.29, 1.18, { cast: false });
  add(box(0.09, 0.36, 0.22), cer, 0.05, 1.5, 1.05, { comp: 'shower' });
  add(cyl(0.01, 0.01, 0.7, 10), chrome, 0.05, 1.75, 1.32);
  add(cyl(0.07, 0.07, 0.015, 24), chrome, 0.16, 2.08, 1.32, { rot: [0, 0, 0.5] });
  [[0.3, 2.4], [0.42, 2.4]].forEach(([x, z]) => add(cyl(0.018, 0.018, 0.09, 12), chrome, x, 0.6, z));

  // Rug, stool, pendant, extractor
  add(plane(0.75, 1.5), M({ map: canvasTex(256, 512, rug), roughness: 1 }, false), 1.5, 0.006, 1.75, { rot: [-Math.PI / 2, 0, 0], cast: false });
  add(cyl(0.16, 0.16, 0.035, 28), wood, 0.32, 0.4, 0.42);
  [0, 2.1, 4.2].forEach(a => add(cyl(0.016, 0.02, 0.4, 8), wood, 0.32 + Math.cos(a) * 0.11, 0.2, 0.42 + Math.sin(a) * 0.11));
  add(cyl(0.004, 0.004, 0.32, 6), M({ color: '#222', roughness: 0.6 }, false), 1.15, 2.44, 1.7, { cast: false });
  const shade = add(cyl(0.07, 0.13, 0.17, 28, 1), new THREE.MeshPhysicalMaterial({ color: '#fff', roughness: 0.15, transmission: 0.7, thickness: 0.02, transparent: true, opacity: 0.7, emissive: '#ffcf8a', emissiveIntensity: 0 }),
    1.15, 2.2, 1.7, { cast: false, comp: 'lamp' });
  add(cyl(0.13, 0.13, 0.02, 28), white, 0.55, 2.59, 0.9, { cast: false, comp: 'fan' });

  // Landing: three plates on the wall beside the door, placeholder consumer unit
  const plate = M({ color: '#f4f2ea', roughness: 0.35 }, false);
  const pz = RL + 0.125;
  add(box(0.086, 0.146, 0.012), plate, 1.45, 1.58, pz, { comp: 'iso' });
  const isoRocker = add(box(0.02, 0.04, 0.012), plate, 1.45, 1.58, pz + 0.008, { comp: 'iso' });
  const neon = add(cyl(0.004, 0.004, 0.004, 10), new THREE.MeshStandardMaterial({ color: '#501', emissive: '#ff2a1a', emissiveIntensity: 3 }), 1.45, 1.635, pz + 0.007, { rot: [Math.PI / 2, 0, 0], cast: false });
  add(box(0.086, 0.086, 0.012), plate, 1.45, 1.2, pz, { comp: 'sw2' });
  [-0.009, 0.009].forEach(dx => add(box(0.015, 0.03, 0.012), plate, 1.45 + dx, 1.2, pz + 0.007, { comp: 'sw2' }));
  add(box(0.086, 0.07, 0.012), plate, 1.45, 0.65, pz, { comp: 'swlow' });
  add(box(0.014, 0.02, 0.012), plate, 1.45, 0.65, pz + 0.007, { comp: 'swlow' });
  add(box(0.09, 0.26, 0.4), M({ color: '#eceae4', roughness: 0.4 }, false), RW - 0.05, 1.78, 3.9, { comp: 'cu' });
  add(box(0.01, 0.1, 0.3), M({ color: '#2b3238', roughness: 0.3 }, false), RW - 0.098, 1.78, 3.9, { comp: 'cu' });
  // Back boxes and cistern, hidden until X-ray
  const steel = new THREE.MeshStandardMaterial({ color: '#9aa3aa', metalness: 0.8, roughness: 0.4 });
  [[1.58, 0.13], [1.2, 0.075], [0.65, 0.06]].forEach(([y, h]) => add(box(0.075, h, 0.04), steel, 1.45, y, RL + 0.09, { cast: false }));
  const cisternM = new THREE.MeshPhysicalMaterial({ color: '#eef1f2', roughness: 0.3, transparent: true, opacity: 0.45, depthWrite: false });
  add(box(0.14, 0.42, 0.46), cisternM, 2.19, 0.67, 0.45, { cast: false, comp: 'cistern' });
  const water = add(box(0.12, 0.38, 0.44), new THREE.MeshStandardMaterial({ color: '#3aa8f5', emissive: '#1b6fb5', emissiveIntensity: 0.6, transparent: true, opacity: 0.7 }), 2.19, 0.67, 0.45, { cast: false });
  add(box(0.03, 0.045, 0.03), new THREE.MeshStandardMaterial({ color: '#c9a94e', metalness: 0.9, roughness: 0.3 }), 2.19, 0.32, 0.78, { cast: false, comp: 'isovalve' });
  add(cyl(0.035, 0.035, 0.1, 16), new THREE.MeshStandardMaterial({ color: '#f1f1ea', roughness: 0.4 }), 2.19, 0.5, 1.5, { cast: false, comp: 'trap' });
  add(box(0.04, 0.05, 0.04), new THREE.MeshStandardMaterial({ color: '#c9a94e', metalness: 0.9, roughness: 0.3 }), 2.19, -0.1, 4.25, { cast: false, comp: 'stopcock' });

  // ---------- services: tubes with travelling beads ----------
  const routes = PATHS.filter(p => p.scene === 'model').map(p => {
    const sys = SYSTEMS[p.sys];
    const pts = p.pts.map(a => new THREE.Vector3(...a));
    const mat = new THREE.MeshStandardMaterial({ color: sys.body, metalness: p.sys === 'cold' || p.sys === 'hot' ? 0.9 : 0.1, roughness: 0.35, emissive: sys.color, emissiveIntensity: 0.25 });
    const segs = []; let total = 0;
    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i], b = pts[i + 1], len = a.distanceTo(b);
      const m = new THREE.Mesh(cyl(p.r, p.r, len, 14), mat);
      m.position.copy(a).lerp(b, 0.5);
      m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize());
      scene.add(m);
      const j = new THREE.Mesh(new THREE.SphereGeometry(p.r, 12, 8), mat); j.position.copy(b); scene.add(j);
      segs.push({ a, b, len, from: total }); total += len;
    }
    const beadMat = new THREE.MeshBasicMaterial({ color: sys.color });
    const spacing = p.sys === 'power' || p.sys === 'lighting' ? 0.16 : 0.2;
    const beads = Array.from({ length: Math.max(2, Math.ceil(total / spacing)) }, () => {
      const m = new THREE.Mesh(new THREE.SphereGeometry(Math.max(p.r * 1.25, 0.016), 10, 8), beadMat); scene.add(m); return m;
    });
    return { p, mat, segs, total, beads, spacing, phase: 0 };
  });
  const along = (r, d, out) => {
    for (const s of r.segs) if (d <= s.from + s.len) return out.copy(s.a).lerp(s.b, (d - s.from) / s.len);
    return out.copy(r.segs[r.segs.length - 1].b);
  };

  // ---------- picking ----------
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  let downAt = null;
  renderer.domElement.addEventListener('pointerdown', e => { downAt = [e.clientX, e.clientY]; });
  renderer.domElement.addEventListener('pointerup', e => {
    if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5) return;
    const r = renderer.domElement.getBoundingClientRect();
    ndc.set((e.clientX - r.left) / r.width * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const hit = ray.intersectObjects(scene.children).find(h => h.object.userData.comp);
    if (hit) onPick(hit.object.userData.comp);
  });

  let xr = -1, last = 0;
  const v3 = new THREE.Vector3();

  function frame(t) {
    const S = getState();
    const dt = Math.min(0.05, t - last); last = t;
    const w = host.clientWidth, h = host.clientHeight;
    if (w && h && (renderer.domElement.width !== Math.round(w * renderer.getPixelRatio()) || renderer.domElement.height !== Math.round(h * renderer.getPixelRatio()))) {
      renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
    }
    // Ease the shell between solid and glass
    const target = S.xray === 'off' ? 0 : 1;
    if (xr < 0) xr = target;
    if (Math.abs(xr - target) > 0.001 || frame.dirty !== target) {
      xr += (target - xr) * Math.min(1, dt * 6); frame.dirty = target;
      shell.forEach(m => { m.transparent = xr > 0.02; m.opacity = 1 - 0.87 * xr; m.depthWrite = xr < 0.5; });
      cer.transparent = xr > 0.02; cer.opacity = 1 - 0.6 * xr;
      scene.background.copy(bgSolid).lerp(bgXray, xr);
      sun.intensity = 2.6 - 1.6 * xr;
    }
    routes.forEach(r => {
      const f = flowOf(r.p.id, r.p.sys, S);
      const focus = !S.focus || S.focus === r.p.sys;
      r.mat.emissive.set(f.dead ? '#ff2a2a' : SYSTEMS[r.p.sys].color);
      r.mat.emissiveIntensity = (f.dead ? 0.5 + 0.4 * Math.sin(t * 6) : 0.3 + 0.5 * xr) * (focus ? 1 : 0.25);
      const on = f.speed > 0 && !f.dead;
      r.phase = (r.phase + dt * f.speed * 0.9) % r.spacing;
      r.beads.forEach((b, i) => {
        const d = i * r.spacing + r.phase;
        b.visible = on && d < r.total;
        if (b.visible) along(r, d, b.position);
      });
    });
    const lv = cisternLevel(S);
    water.scale.y = Math.max(0.02, lv); water.position.y = 0.48 + 0.19 * lv;
    const lit = S.light && S.scenario !== 'lights-out';
    lamp.intensity = lit ? 2.2 : 0; shade.material.emissiveIntensity = lit ? 1.4 : 0;
    const powered = S.scenario !== 'shower-dead' && S.scenario !== 'rcd-trip';
    neon.material.emissiveIntensity = powered && S.iso ? 3 : 0;
    isoRocker.rotation.x = S.iso ? 0.25 : -0.25;
    controls.update();
    renderer.render(scene, camera);
  }

  // Screen position of a model point, as fractions of the host. Null when behind the camera.
  function project(p) {
    v3.set(p[0], p[1], p[2]).project(camera);
    if (v3.z > 1) return null;
    return [(v3.x + 1) / 2, (1 - v3.y) / 2];
  }

  return { frame, project };
}
