// X-ray overlay drawn on top of a real photo. All geometry is in the photo's own 1500 x 2000 pixels.
import { SYSTEMS, PATHS, F, flowOf, cisternLevel } from './data.js';

const W = 1500, H = 2000;

export function createPhotoView(canvas, scene, getState) {
  const ctx = canvas.getContext('2d');
  const paths = PATHS.filter(p => p.scene === scene);
  let lens = null; // [x, y] in photo pixels while the pointer is over the photo

  function resize() {
    const r = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  }

  const toPhoto = e => {
    const r = canvas.getBoundingClientRect();
    return [(e.clientX - r.left) / r.width * W, (e.clientY - r.top) / r.height * H];
  };
  canvas.addEventListener('pointermove', e => { lens = toPhoto(e); });
  canvas.addEventListener('pointerdown', e => { lens = toPhoto(e); });
  canvas.addEventListener('pointerleave', () => { lens = null; });

  function trace(pts) {
    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
  }
  function poly(pts) { trace(pts); ctx.closePath(); }

  function drawPipe(p, S, t) {
    const sys = SYSTEMS[p.sys];
    const f = flowOf(p.id, p.sys, S);
    const focus = !S.focus || S.focus === p.sys;
    const alpha = (f.dead ? 0.4 : 1) * (focus ? 1 : 0.28);
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.setLineDash([]);
    // Coloured halo marks the system
    ctx.globalAlpha = alpha * 0.9;
    ctx.shadowColor = f.dead ? '#ff4b4b' : sys.color;
    ctx.shadowBlur = 30;
    ctx.strokeStyle = f.dead ? '#7a2c2c' : sys.color;
    ctx.lineWidth = p.w + 12;
    trace(p.pts); ctx.stroke();
    ctx.shadowBlur = 0;
    // Body in the real material colour, shaded like a cylinder
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = '#1c1d22'; ctx.lineWidth = p.w + 2; trace(p.pts); ctx.stroke();
    ctx.strokeStyle = sys.body; ctx.lineWidth = p.w; trace(p.pts); ctx.stroke();
    ctx.strokeStyle = 'rgba(20,22,30,.34)'; ctx.lineWidth = p.w * 0.5;
    ctx.save(); ctx.translate(p.w * 0.2, p.w * 0.2); trace(p.pts); ctx.stroke(); ctx.restore();
    ctx.strokeStyle = 'rgba(255,255,255,.6)'; ctx.lineWidth = Math.max(1.5, p.w * 0.14);
    ctx.save(); ctx.translate(-p.w * 0.22, -p.w * 0.22); trace(p.pts); ctx.stroke(); ctx.restore();
    // Moving charge or water
    if (f.speed > 0 && !f.dead) {
      const dash = Math.max(16, p.w * 1.1), gap = dash * 1.7;
      ctx.globalAlpha = focus ? 1 : 0.3;
      ctx.globalCompositeOperation = 'lighter';
      ctx.setLineDash([dash, gap]);
      ctx.lineDashOffset = -((t * 190 * f.speed) % (dash + gap));
      ctx.shadowColor = sys.color; ctx.shadowBlur = 18;
      ctx.strokeStyle = sys.color; ctx.lineWidth = Math.max(5, p.w * 0.55);
      trace(p.pts); ctx.stroke();
      ctx.strokeStyle = 'rgba(255,255,255,.85)'; ctx.lineWidth = Math.max(2, p.w * 0.2);
      trace(p.pts); ctx.stroke();
      ctx.setLineDash([]); ctx.shadowBlur = 0;
      ctx.globalCompositeOperation = 'source-over';
    }
    ctx.globalAlpha = 1;
  }

  function box(x, y, w, h, label) {
    ctx.setLineDash([]);
    ctx.fillStyle = 'rgba(160,175,190,.16)';
    ctx.strokeStyle = 'rgba(205,220,235,.8)';
    ctx.lineWidth = 3;
    ctx.fillRect(x, y, w, h); ctx.strokeRect(x, y, w, h);
    if (label) note(label, x + w + 16, y + h / 2 + 8);
  }
  function note(text, x, y, align = 'left') {
    ctx.font = '500 25px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textAlign = align;
    ctx.fillStyle = 'rgba(214,228,240,.82)';
    ctx.fillText(text, x, y);
  }

  function landingExtras() {
    // Safe zone strip and door lining
    ctx.fillStyle = 'rgba(255,171,31,.07)';
    poly([[836 - 150, 0], [836 + 150, 0], [796 + 150, 2000], [796 - 150, 2000]]); ctx.fill();
    ctx.setLineDash([14, 12]); ctx.lineWidth = 2; ctx.strokeStyle = 'rgba(255,200,120,.45)';
    trace([[836 - 150, 0], [796 - 150, 2000]]); ctx.stroke();
    trace([[836 + 150, 0], [796 + 150, 2000]]); ctx.stroke();
    ctx.setLineDash([]);
    note('cable safe zone', 1000, 90);
    note('no fixings in this strip', 1000, 126);
    ctx.fillStyle = 'rgba(190,160,120,.13)';
    poly([[548, 0], [668, 0], [676, 2000], [556, 2000]]); ctx.fill();
    note('door lining, timber', 470, 1560, 'right');
    // Back boxes behind the plates
    box(760, 258, 136, 252, null);
    box(757, 942, 118, 116, '35 mm back box');
    box(749, 1866, 98, 78, null);
    note('10 mm² twin and earth', 1000, 300);
    note('supply down, load up', 1000, 336);
    note('1.5 mm² switch drop', 470, 820, 'right');
  }

  function bathroomExtras(S) {
    // Cavity behind the tiled face
    ctx.fillStyle = 'rgba(120,150,180,.10)';
    poly([F(908, 0), F(1500, 0), F(1500, 1), F(908, 1)]); ctx.fill();
    ctx.setLineDash([14, 12]); ctx.lineWidth = 2; ctx.strokeStyle = 'rgba(205,220,235,.5)';
    poly([F(908, 0), F(1500, 0), [1500, 2000], F(908, 1)]); ctx.stroke();
    ctx.setLineDash([]);
    // Cistern with live water level
    const a = F(925, 0.08), b = F(1085, 0.08), c = F(1085, 0.5), d = F(925, 0.5);
    const lv = cisternLevel(S);
    const mix = (p, q, k) => [p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k];
    ctx.fillStyle = 'rgba(77,184,255,.42)';
    poly([mix(d, a, lv * 0.9), mix(c, b, lv * 0.9), c, d]); ctx.fill();
    ctx.fillStyle = 'rgba(230,236,240,.12)';
    ctx.strokeStyle = 'rgba(230,236,240,.9)'; ctx.lineWidth = 4;
    poly([a, b, c, d]); ctx.fill(); ctx.stroke();
    // Fill valve and flush valve inside
    ctx.lineWidth = 5; ctx.strokeStyle = 'rgba(230,236,240,.75)';
    trace([F(1068, 0.3), F(1068, 0.16), F(1040, 0.16)]); ctx.stroke();
    trace([F(1005, 0.5), F(1005, 0.2)]); ctx.stroke();
    ctx.beginPath(); ctx.arc(...F(1005, 0.18), 13, 0, 7); ctx.stroke();
    // Isolating valve on the cistern feed
    const v = F(1110, 0.74);
    ctx.fillStyle = '#d8c27a'; ctx.strokeStyle = '#1c1d22'; ctx.lineWidth = 3;
    ctx.fillRect(v[0] - 14, v[1] - 22, 28, 44); ctx.strokeRect(v[0] - 14, v[1] - 22, 28, 44);
    ctx.strokeStyle = '#3a3222'; ctx.lineWidth = 5;
    trace([[v[0], v[1] - 12], [v[0], v[1] + 12]]); ctx.stroke();
    // Blockage marker
    if (S.scenario === 'basin-slow') {
      const b2 = F(1245, 0.52);
      ctx.fillStyle = 'rgba(120,84,50,.95)';
      ctx.beginPath(); ctx.ellipse(b2[0], b2[1], 20, 12, 0, 0, 7); ctx.fill();
    }
    note('cold in', 1484, F(1500, 0.985)[1], 'right');
    note('hot in', 1484, F(1500, 0.845)[1], 'right');
  }

  function draw(t) {
    resize();
    const S = getState();
    ctx.setTransform(canvas.width / W, 0, 0, canvas.height / H, 0, 0);
    ctx.clearRect(0, 0, W, H);
    if (S.xray === 'off') return;
    if (S.xray === 'lens' && !lens) return;
    ctx.save();
    if (S.xray === 'lens') { ctx.beginPath(); ctx.arc(lens[0], lens[1], 300, 0, 7); ctx.clip(); }
    ctx.fillStyle = 'rgba(6,16,32,.6)';
    ctx.fillRect(0, 0, W, H);
    if (scene === 'landing') landingExtras(); else bathroomExtras(S);
    const order = { waste: 0, hot: 1, cold: 2, lighting: 3, power: 4 };
    [...paths].sort((p, q) => order[p.sys] - order[q.sys]).forEach(p => drawPipe(p, S, t));
    ctx.restore();
    if (S.xray === 'lens') {
      ctx.setLineDash([]); ctx.lineWidth = 5; ctx.strokeStyle = 'rgba(255,255,255,.85)';
      ctx.beginPath(); ctx.arc(lens[0], lens[1], 300, 0, 7); ctx.stroke();
    }
  }

  return { draw };
}
