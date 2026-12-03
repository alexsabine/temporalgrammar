/* ---------- the page: controls, read-outs and charts ---------- */
(function () {
  const $ = id => document.getElementById(id), TAU = JM.TAU, P = JM.P, { clamp, lerp, sstep } = JM;
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const C = { s1: css('--s1'), s2: css('--s2'), s3: css('--s3'), s4: css('--s4'), s5: css('--s5'), s6: css('--s6'), t1: '#e9f0f6', t2: '#9db0c2', t3: '#6f8498', grid: 'rgba(150,190,225,.13)', axis: 'rgba(150,190,225,.3)' };
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let jelly = JM.make({ seed: (Date.now() % 9973) + 1, hour: window.HOUR === undefined ? 15.4 : window.HOUR, depth: window.DEPTH === undefined ? 4.6 : window.DEPTH });
  jelly.set.hold = window.HOLD === undefined ? true : !!window.HOLD; jelly.set.flow = 0.5;
  for (let i = 0; i < 2400; i++) jelly.step(1 / 60, 1);   /* a few beats before the curtain goes up */
  let S = jelly.S; window.JM = JM; window.jelly = jelly;
  const cv = $('gl');
  try { GFX.init(cv, jelly); } catch (e) { $('nogl').style.display = 'grid'; console.error(e); return; }
  GFX.view.az = GFX.view.taz = jelly.S.sunAz + Math.PI + 0.3;   /* begin facing the sun, with the animal against the light */
  window.GFX = GFX; if (reduce) GFX.view.auto = false;

  /* ---- state ---- */
  const SPEEDS = [{ M: 0.25, W: 1 }, { M: 1, W: 1 }, { M: 1, W: 60 }, { M: 1, W: 600 }];
  let sp = 1, paused = false, layer = 0, touchMode = false, names = false, tab = 'motion';
  const NSC = 480, sc = { t: new Float32Array(NSC), q: new Float32Array(NSC), th: new Float32Array(NSC), rc: new Float32Array(NSC), v: new Float32Array(NSC), at: 0, n: 0 };
  let log = [], lastLog = -1e9;
  function resetLogs() { sc.at = 0; sc.n = 0; log = []; lastLog = -1e9; }

  /* ---- words for each layer ---- */
  const CAPS = [
    { h: 'The living animal', p: ['A mauve stinger about seven centimetres across: a clear bell with pink warts, eight tentacles, and four frilled arms round the mouth. It has no brain, no heart, no gills and no bones. It is about 94 per cent water.', 'Drag to look round it. Tap the bell to touch it. After dark a touch makes it glow.'], lg: [] },
    { h: 'Muscle and jelly', p: ['A ring of muscle one cell thick squeezes the bell. Nothing pulls it open again: the jelly is springy, and it recoils by itself. The animal then coasts while the water it has set spinning pushes it on.'], eq: 'q″ = ω²(F·a − q) − 2ζω·q′\nbell closure q, muscle drive a, spring ω', lg: [['#ff5a1e', 'Muscle switched on'], ['#4d6bff', 'Jelly under strain']] },
    { h: 'Nerves', p: ['Eight small organs on the margin, the rhopalia, each count up to a beat. The first to finish fires. Its signal runs both ways round the bell through a net of nerves at about 0.7 metres a second, sets the muscle off, and resets the other seven.', 'A second, slower net carries touch and the news of food.'], eq: 'beat starts when max(φ₁ … φ₈) = 1\ndelay round the bell = arc ÷ 0.7 m/s', lg: [['#59e6ff', 'Motor net'], ['#d96bff', 'Diffuse net'], ['#ffd966', 'The rhopalium that led']] },
    { h: 'Gut and food', p: ['A copepod that brushes a tentacle is stung and held. It is passed to an oral arm, carried up the groove to the mouth, and digested in the stomach in about four hours. Sixteen pouches spread the food through the bell. There is one opening: what cannot be used goes back out of the mouth.'], eq: 'dG/dt = eaten − k·G\nassimilated = 0.85·k·G', lg: [['#ffa02e', 'Food and what is made from it']] },
    { h: 'The water', p: ['Each squeeze sheds a ring of spinning water from the margin. Its push back on the bell is the thrust. As the bell reopens a second ring, turning the other way, forms underneath and pushes on the bell during the pause: about a third of the distance comes free.', 'The same rings sweep prey in past the tentacles.'], eq: 'dΓ/dt ≈ ½·u²   (u: speed of the margin)\nthrust = ρ·πR²·dΓ/dt', lg: [['#33a0ff', 'Ring from the squeeze'], ['#ff6b1f', 'Ring from the refill'], ['#8feaff', 'Faster water']] },
    { h: 'Light and sting', p: ['Every wart is a battery of stinging cells, and the skin between carries cells that make light. A touch at night sends a wave of blue light, peak 469 nanometres, across the bell. By day there is no glow at all, and each flash uses some of a store that takes about half an hour to refill.'], eq: 'glow = touch × night × dark-adapted × store', lg: [['#3d9bff', 'Light cells, by how ready they are'], ['#ff7a3a', 'Stinging cells']] }
  ];
  function setLayer(i) {
    layer = i; document.querySelectorAll('#layers button').forEach(b => b.setAttribute('aria-pressed', String(+b.dataset.layer === i)));
    const c = CAPS[i]; $('cap').innerHTML = '<h2>' + c.h + '</h2>' + c.p.map(t => '<p>' + t + '</p>').join('') + (c.eq ? '<code class="eq">' + c.eq + '</code>' : '') + (c.lg.length ? '<ul class="legend">' + c.lg.map(l => '<li><b style="background:' + l[0] + '"></b>' + l[1] + '</li>').join('') + '</ul>' : '');
    buildLabels();
  }

  /* ---- names in the scene ---- */
  const LABELS = [
    [['Bell', 'b', 0.3, 0.5, 0], ['Wart', 'b', 0.62, -0.5, 0], ['Lappet', 'b', 1.06, 0.2, 0], ['Rhopalium', 'r', 0], ['Tentacle', 'c', 0, 12], ['Oral arm', 'c', 8, 11], ['Gonad', 'b', 0.35, 0.0, 1, 1]],
    [['Swimming muscle', 'b', 0.7, 0.4, 1], ['Radial muscle', 'b', 0.93, -0.4, 1], ['Jelly (mesoglea)', 'b', 0.2, 0, 0]],
    [['Rhopalium: a pacemaker', 'r', 0], ['Motor nerve net', 'b', 0.6, 0.5, 1], ['Diffuse nerve net', 'b', 0.4, -0.6, 0], ['Tentacle nerves', 'c', 1, 8]],
    [['Stomach', 'b', 0.12, 0, 1], ['Gastric pouch', 'b', 0.62, 0.4, 1], ['Mouth', 'm'], ['Oral arm: the way in', 'c', 9, 9], ['Tentacle: the trap', 'c', 0, 14]],
    [['Ring from the squeeze', 'g', 0], ['Ring from the refill', 'g', 1], ['Margin: where rings are shed', 'b', 1.0, 0.3, 0]],
    [['Wart: stinging and light cells', 'b', 0.55, 0.3, 0], ['Stinging batteries', 'c', 0, 10], ['Arm warts', 'c', 8, 8]]
  ];
  let labelEls = [];
  function buildLabels() { const box = $('labels'); box.innerHTML = ''; labelEls = []; if (!names) return; for (const l of LABELS[layer]) { const d = document.createElement('div'); d.textContent = l[0]; box.appendChild(d); labelEls.push({ d, l }); } }
  const lcol = JM.mkCol(), lqs = new Float32Array(JM.NPF), pr = { x: 0, y: 0, vis: true }, pc = { x: 0, y: 0, vis: true };
  function placeLabels() {
    if (!names || !labelEls.length) return; lqs.fill(S.qm); JM.bellColumn(lqs, lcol); const ds = JM.SMAX / (JM.NPF - 1), cam = GFX.camera.position;
    GFX.project(0, 0, 0, pc); const thc = Math.atan2(cam.x * S.e2[0] + cam.y * S.e2[1] + cam.z * S.e2[2], cam.x * S.e1[0] + cam.y * S.e1[1] + cam.z * S.e1[2]);
    for (const { d, l } of labelEls) { let ok = true;
      if (l[1] === 'b') { const i = Math.min(JM.NPF - 1, Math.round(l[2] / ds)); let th = thc + l[3]; if (l[5]) th = Math.round(th / (TAU / 4)) * TAU / 4; GFX.project(th, (l[4] ? lcol.rs[i] : lcol.r[i]) * S.Ls, ((l[4] ? lcol.ys[i] : lcol.y[i]) + JM.ORIGIN) * S.Ls, pr); }
      else if (l[1] === 'r') { const th = Math.round((thc + 0.9) / (TAU / 8)) * TAU / 8; GFX.project(th, JM.tab(JM.TAB.rM, S.qm) * S.Ls, (JM.tab(JM.TAB.yM, S.qm) + JM.ORIGIN) * S.Ls, pr); }
      else if (l[1] === 'c') GFX.projectChain(l[2], l[3], pr);
      else if (l[1] === 'm') GFX.project(0, 0, (JM.tab(JM.TAB.y0s, S.qm) + JM.ORIGIN - 0.5) * S.Ls, pr);
      else if (l[1] === 'g') { const g = S.rings.filter(r => !!r.stop === !!l[2]).pop(); if (g && g.G > 3e-5) { const ux = Math.abs(g.ny) < 0.9 ? g.nz : 0, uz = Math.abs(g.ny) < 0.9 ? -g.nx : g.ny, ul = Math.hypot(ux, uz) || 1; GFX.projectW(g.x + ux / ul * g.R, g.y, g.z + uz / ul * g.R, pr); } else ok = false; }
      if (!ok || !pr.vis) { d.style.opacity = 0; continue; } d.style.opacity = 1; d.className = pr.x < pc.x ? 'l' : ''; d.style.transform = 'translate(' + pr.x.toFixed(1) + 'px,' + (pr.y - 6).toFixed(1) + 'px)'; }
  }

  /* ---- what has just happened ---- */
  const lastSaid = {};
  function say(key, text, gap) { const now = performance.now(); if (lastSaid[key] && now - lastSaid[key] < (gap || 2500)) return; lastSaid[key] = now; const f = $('feed'), d = document.createElement('div'); d.textContent = text; f.prepend(d); while (f.children.length > 4) f.lastChild.remove(); setTimeout(() => d.remove(), 7200); }
  function events() {
    for (const e of S.ev) {
      if (e.type === 'catch') say('catch', e.chain < JM.NTENT ? 'A copepod is stung and held by a tentacle.' : 'A copepod is caught on an oral arm.', 3500);
      else if (e.type === 'swallow') say('sw', 'Swallowed. The gut is ' + Math.round(100 * S.G / jelly.gutMax()) + ' per cent full.', 5000);
      else if (e.type === 'touch') { if (e.amp > 0.08) say('touch', 'It glows, and swims harder.', 1200); else if (JM.dayness(S.sunEl) > 0.5) say('touch', 'No glow by day. It swims harder.', 1200); else if (S.lum < 0.15) say('touch', 'The light store is spent. It refills in about half an hour.', 1200); else say('touch', 'Not yet used to the dark: no glow.', 1200); }
      else if (e.type === 'death') say('death', 'The medusa has died. Open Sea for a new one.', 1);
    }
  }

  /* ---- charts ---- */
  function fit(c) { if (!c._h) { c._h = +c.getAttribute('height'); c.style.height = c._h + 'px'; } const r = c.getBoundingClientRect(), d = Math.min(2, devicePixelRatio || 1), w = Math.max(10, Math.round(r.width * d)), h = Math.max(10, Math.round(c._h * d)); if (c.width !== w || c.height !== h) { c.width = w; c.height = h; } const g = c.getContext('2d'); g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, r.width, c._h); g.font = '500 10.5px Inter, system-ui, sans-serif'; g.textBaseline = 'middle'; return { g, w: r.width, h: c._h }; }
  const hover = {}; let tipFor = null;
  function bindHover(id) { const c = $(id); c.addEventListener('pointermove', e => { const r = c.getBoundingClientRect(); hover[id] = { x: e.clientX - r.left, y: e.clientY - r.top, cx: e.clientX, cy: e.clientY }; tipFor = id; }); c.addEventListener('pointerleave', () => { delete hover[id]; if (tipFor === id) { tipFor = null; $('tip').style.display = 'none'; } }); }
  ['c-scope', 'c-budget', 'c-store', 'c-col', 'c-dvm', 'c-phase', 'c-raster'].forEach(bindHover);
  function tip(id, html) { if (tipFor !== id) return; const t = $('tip'), h = hover[id]; t.innerHTML = html; t.style.display = 'block'; const w = t.offsetWidth; t.style.left = Math.max(6, Math.min(innerWidth - w - 6, h.cx - w - 14)) + 'px'; t.style.top = Math.max(6, h.cy - 14) + 'px'; }
  const row = (col, name, val) => '<div><b style="background:' + col + '"></b><span>' + name + '</span> ' + val + '</div>';
  const scAt = k => (sc.at - sc.n + k + NSC * 2) % NSC;
  function niceMax(v, min) { v = Math.max(v, min); const p = Math.pow(10, Math.floor(Math.log10(v))), m = v / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p; }
  function strip(g, x0, y0, w, h, label, unit, arr, col, lo, hi, tNow, fill) {
    g.strokeStyle = C.grid; g.lineWidth = 1; g.beginPath(); g.moveTo(x0, y0 + h + 0.5); g.lineTo(x0 + w, y0 + h + 0.5); g.stroke();
    if (lo < 0) { const yz = y0 + h - (0 - lo) / (hi - lo) * h; g.setLineDash([2, 3]); g.beginPath(); g.moveTo(x0, yz); g.lineTo(x0 + w, yz); g.stroke(); g.setLineDash([]); }
    g.fillStyle = C.t2; g.textAlign = 'left'; g.fillText(label, x0 + 2, y0 + 7); g.fillStyle = C.t3; g.textAlign = 'right'; g.fillText((hi >= 10 ? hi.toFixed(0) : hi.toFixed(1)) + ' ' + unit, x0 + w - 2, y0 + 7);
    if (sc.n < 2) return; g.beginPath();
    for (let k = 0; k < sc.n; k++) { const i = scAt(k), x = x0 + w - (tNow - sc.t[i]) / 8 * w, y = y0 + h - (clamp(arr[i], lo, hi) - lo) / (hi - lo) * h; if (k) g.lineTo(x, y); else g.moveTo(x, y); }
    if (fill) { const i0 = scAt(0); g.lineTo(x0 + w, y0 + h - (0 - lo) / (hi - lo) * h); g.lineTo(x0 + w - (tNow - sc.t[i0]) / 8 * w, y0 + h - (0 - lo) / (hi - lo) * h); g.closePath(); g.fillStyle = col; g.globalAlpha = 0.55; g.fill(); g.globalAlpha = 1; }
    else { g.strokeStyle = col; g.lineWidth = 2; g.lineJoin = 'round'; g.stroke(); }
  }
  let thMax = 4, vMax = 4;
  function drawScope() {
    const { g, w, h } = fit($('c-scope')), x0 = 8, ww = w - 16, hh = (h - 26) / 3 - 8, tNow = S.tm; let tm = 0.5, vm = 1;
    g.save(); g.beginPath(); g.rect(x0, 0, ww, h); g.clip();
    for (let k = 0; k < sc.n; k++) { const i = scAt(k); tm = Math.max(tm, sc.th[i]); vm = Math.max(vm, sc.v[i]); } thMax = lerp(thMax, niceMax(tm, 1), 0.1); vMax = lerp(vMax, niceMax(vm, 2), 0.1);
    for (let s = 0; s <= 8; s++) { const x = x0 + ww - s / 8 * ww; g.strokeStyle = C.grid; g.beginPath(); g.moveTo(x + 0.5, 4); g.lineTo(x + 0.5, h - 18); g.stroke(); }
    strip(g, x0, 6, ww, hh, 'Bell closed', '%', sc.q, C.s6, 0, 100, tNow);
    strip(g, x0, 6 + hh + 12, ww, hh, 'Thrust', 'mN', sc.rc, C.s1, -thMax * 0.35, thMax, tNow, true);
    strip(g, x0, 6 + hh + 12, ww, hh, '', 'mN', sc.th, C.s2, -thMax * 0.35, thMax, tNow);
    strip(g, x0, 6 + 2 * (hh + 12), ww, hh, 'Speed', 'cm/s', sc.v, C.s3, 0, vMax, tNow);
    g.restore(); g.fillStyle = C.t3; g.textAlign = 'center'; for (let s = 0; s <= 8; s += 2) g.fillText(s ? '−' + s + ' s' : 'now', clamp(x0 + ww - s / 8 * ww, 18, w - 16), h - 8);
    /* legend for the thrust strip */
    g.textAlign = 'left'; g.fillStyle = C.s2; g.fillRect(x0 + 44, 6 + hh + 12 + 6, 10, 2.5); g.fillStyle = C.t3; g.fillText('all', x0 + 58, 6 + hh + 19); g.fillStyle = C.s1; g.globalAlpha = 0.6; g.fillRect(x0 + 78, 6 + hh + 15, 9, 8); g.globalAlpha = 1; g.fillStyle = C.t3; g.fillText('free push from the refill ring', x0 + 91, 6 + hh + 19);
    const hv = hover['c-scope']; if (hv && sc.n > 2) { const t = tNow - (x0 + ww - hv.x) / ww * 8; let best = scAt(sc.n - 1), bd = 1e9; for (let k = 0; k < sc.n; k++) { const i = scAt(k), d = Math.abs(sc.t[i] - t); if (d < bd) { bd = d; best = i; } }
      g.strokeStyle = C.axis; g.beginPath(); g.moveTo(hv.x + 0.5, 4); g.lineTo(hv.x + 0.5, h - 18); g.stroke();
      tip('c-scope', '<div><span>' + (tNow - sc.t[best]).toFixed(1) + ' s ago</span></div>' + row(C.s6, 'Bell closed', sc.q[best].toFixed(0) + ' %') + row(C.s2, 'Thrust', sc.th[best].toFixed(2) + ' mN') + row(C.s1, 'of which free', sc.rc[best].toFixed(2) + ' mN') + row(C.s3, 'Speed', sc.v[best].toFixed(2) + ' cm/s')); }
  }
  function drawRaster() {
    const { g, w, h } = fit($('c-raster')), x0 = 26, ww = w - 34, rh = (h - 22) / 8, tNow = S.tm;
    for (let i = 0; i < 8; i++) { const y = 4 + rh * (i + 0.5); g.strokeStyle = C.grid; g.beginPath(); g.moveTo(x0, y + 0.5); g.lineTo(x0 + ww, y + 0.5); g.stroke(); g.fillStyle = C.t3; g.textAlign = 'right'; g.fillText('R' + (i + 1), x0 - 6, y); }
    const cnt = new Array(8).fill(0); let tot = 0;
    for (const f of S.fired) { const age = tNow - f.t; if (age > 8) continue; cnt[f.i]++; tot++; const x = x0 + ww - age / 8 * ww, y = 4 + rh * (f.i + 0.5); g.fillStyle = C.s1; g.globalAlpha = age < 0.4 ? 1 : 0.8; g.beginPath(); if (g.roundRect) g.roundRect(x - 1.5, y - rh * 0.36, 3, rh * 0.72, 1.5); else g.rect(x - 1.5, y - rh * 0.36, 3, rh * 0.72); g.fill(); g.globalAlpha = 1; }
    g.fillStyle = C.t3; g.textAlign = 'center'; for (let s = 0; s <= 8; s += 2) g.fillText(s ? '−' + s + ' s' : 'now', clamp(x0 + ww - s / 8 * ww, 30, w - 16), h - 8);
    const hv = hover['c-raster']; if (hv) { const i = clamp(Math.floor((hv.y - 4) / rh), 0, 7); tip('c-raster', '<div><span>Rhopalium ' + (i + 1) + '</span></div>' + row(C.s1, 'Beats it led, last 8 s', cnt[i] + ' of ' + tot)); }
  }
  function drawPhase() {
    const { g, w, h } = fit($('c-phase')), x0 = 34, y0 = 10, ww = w - 46, hh = h - 36, vm = vMax;
    g.strokeStyle = C.grid; g.fillStyle = C.t3; for (let i = 0; i <= 4; i++) { const x = x0 + ww * i / 4, y = y0 + hh * i / 4; g.beginPath(); g.moveTo(x + 0.5, y0); g.lineTo(x + 0.5, y0 + hh); g.moveTo(x0, y + 0.5); g.lineTo(x0 + ww, y + 0.5); g.stroke(); g.textAlign = 'center'; g.fillText(String(i * 25), x, y0 + hh + 9); g.textAlign = 'right'; g.fillText((vm * (1 - i / 4)).toFixed(vm < 4 ? 1 : 0), x0 - 5, y); }
    g.textAlign = 'center'; g.fillText('bell closed, %', x0 + ww / 2, h - 6); g.save(); g.translate(9, y0 + hh / 2); g.rotate(-Math.PI / 2); g.fillText('speed, cm/s', 0, 0); g.restore();
    const n = Math.min(sc.n, 200); g.lineWidth = 2; g.lineCap = 'round'; g.strokeStyle = C.s1;
    for (let k = 1; k < n; k++) { const i = scAt(sc.n - n + k), j = scAt(sc.n - n + k - 1); g.globalAlpha = Math.pow(k / n, 1.6); g.beginPath(); g.moveTo(x0 + sc.q[j] / 100 * ww, y0 + hh - clamp(sc.v[j] / vm, 0, 1) * hh); g.lineTo(x0 + sc.q[i] / 100 * ww, y0 + hh - clamp(sc.v[i] / vm, 0, 1) * hh); g.stroke(); }
    g.globalAlpha = 1; if (sc.n) { const i = scAt(sc.n - 1), x = x0 + sc.q[i] / 100 * ww, y = y0 + hh - clamp(sc.v[i] / vm, 0, 1) * hh; g.fillStyle = '#0b1622'; g.beginPath(); g.arc(x, y, 6, 0, TAU); g.fill(); g.fillStyle = C.s1; g.beginPath(); g.arc(x, y, 4, 0, TAU); g.fill();
      if (hover['c-phase']) tip('c-phase', row(C.s1, 'Bell closed', sc.q[i].toFixed(0) + ' %') + row(C.s1, 'Speed', sc.v[i].toFixed(2) + ' cm/s')); }
  }
  /* the last day */
  const DAY = 86400, fmtH = h => { h = ((h % 24) + 24) % 24; const m = Math.floor((h % 1) * 60); return String(Math.floor(h)).padStart(2, '0') + ':' + String(m).padStart(2, '0'); };
  function dayAxis(g, x0, ww, y, h) { g.fillStyle = C.t3; g.textAlign = 'center'; for (let k = 0; k <= 4; k++) { const x = x0 + ww * k / 4; g.strokeStyle = C.grid; g.beginPath(); g.moveTo(x + 0.5, 6); g.lineTo(x + 0.5, y); g.stroke(); g.fillText(k === 4 ? 'now' : fmtH(S.hour - (4 - k) * 6), clamp(x, x0 + 14, x0 + ww - 12), h - 8); } }
  const lx = (e, x0, ww) => x0 + ww - (S.te - e.te) / DAY * ww;
  function logAt(x, x0, ww) { const te = S.te - (x0 + ww - x) / ww * DAY; let b = null, bd = 1e9; for (const e of log) { const d = Math.abs(e.te - te); if (d < bd) { bd = d; b = e; } } return bd < 1800 ? b : null; }
  function waiting(g, w, h) { if (log.length > 3) return; g.fillStyle = C.t3; g.textAlign = 'center'; g.fillText('The record fills as time passes. Try 60× or 600×.', w / 2, h / 2 - 8); }
  function drawBudget() {
    const { g, w, h } = fit($('c-budget')), x0 = 30, ww = w - 40, hh = h - 30; let m = 5; for (const e of log) m = Math.max(m, e.as, e.re); m = niceMax(m, 5);
    for (let i = 0; i <= 2; i++) { const y = 8 + hh * i / 2; g.strokeStyle = C.grid; g.beginPath(); g.moveTo(x0, y + 0.5); g.lineTo(x0 + ww, y + 0.5); g.stroke(); g.fillStyle = C.t3; g.textAlign = 'right'; g.fillText(String(m * (1 - i / 2)), x0 - 5, y); }
    dayAxis(g, x0, ww, 8 + hh, h); waiting(g, w, h);
    for (const [key, col] of [['as', C.s3], ['re', C.s2]]) { g.beginPath(); let f = true; for (const e of log) { const x = lx(e, x0, ww); if (x < x0) continue; const y = 8 + hh - clamp(e[key] / m, 0, 1) * hh; if (f) { g.moveTo(x, y); f = false; } else g.lineTo(x, y); } g.strokeStyle = col; g.lineWidth = 2; g.lineJoin = 'round'; g.stroke(); }
    const hv = hover['c-budget'], e = hv && logAt(hv.x, x0, ww); if (e) { g.strokeStyle = C.axis; g.lineWidth = 1; g.beginPath(); g.moveTo(hv.x + 0.5, 8); g.lineTo(hv.x + 0.5, 8 + hh); g.stroke(); tip('c-budget', '<div><span>' + fmtH(e.hour) + '</span></div>' + row(C.s3, 'Assimilated', e.as.toFixed(1) + ' mg C/day') + row(C.s2, 'Respired', e.re.toFixed(1) + ' mg C/day')); }
  }
  function drawStore() {
    const { g, w, h } = fit($('c-store')), x0 = 30, ww = w - 40, hh = (h - 30) / 2 - 6;
    dayAxis(g, x0, ww, h - 20, h);
    const rows = [['gut', 'Gut, % full', C.s4, 100], ['cond', 'Reserve, % of a well-fed animal', C.s1, 200]];
    rows.forEach((r, k) => { const y0 = 6 + k * (hh + 12); g.strokeStyle = C.grid; g.beginPath(); g.moveTo(x0, y0 + hh + 0.5); g.lineTo(x0 + ww, y0 + hh + 0.5); g.stroke(); g.fillStyle = C.t2; g.textAlign = 'left'; g.fillText(r[1], x0 + 2, y0 + 6); g.fillStyle = C.t3; g.textAlign = 'right'; g.fillText(String(r[3]), x0 - 5, y0 + 4); g.fillText('0', x0 - 5, y0 + hh);
      g.beginPath(); let f = true; for (const e of log) { const x = lx(e, x0, ww); if (x < x0) continue; const y = y0 + hh - clamp(e[r[0]] / r[3], 0, 1) * hh; if (f) { g.moveTo(x, y); f = false; } else g.lineTo(x, y); } g.strokeStyle = r[2]; g.lineWidth = 2; g.lineJoin = 'round'; g.stroke(); });
    const hv = hover['c-store'], e = hv && logAt(hv.x, x0, ww); if (e) { g.strokeStyle = C.axis; g.lineWidth = 1; g.beginPath(); g.moveTo(hv.x + 0.5, 6); g.lineTo(hv.x + 0.5, h - 20); g.stroke(); tip('c-store', '<div><span>' + fmtH(e.hour) + '</span></div>' + row(C.s4, 'Gut', e.gut.toFixed(0) + ' % full') + row(C.s1, 'Reserve', e.cond.toFixed(0) + ' %')); }
  }
  const ZMAX = 400;
  function drawCol() {
    const { g, w, h } = fit($('c-col')), x0 = 40, y0 = 26, hh = h - 36, gap = 8, pw = (w - x0 - 8 - gap * 3) / 4, z = -S.p[1];
    const defs = [['Warmth', '°C', C.s2, zz => jelly.env(zz).T, 10, 28, v => v.toFixed(1) + ' °C'], ['Light', 'lux, powers of ten', C.s4, zz => Math.log10(Math.max(1e-9, jelly.env(zz).lux)), -8, 5, v => '10^' + v.toFixed(1) + ' lux'], ['Oxygen', '% of full', C.s1, zz => jelly.env(zz).o2, 60, 125, v => v.toFixed(0) + ' %'], ['Prey', 'per m³', C.s3, zz => jelly.env(zz).prey, 0, niceMax(700 * jelly.set.prey, 100), v => v.toFixed(0) + ' per m³']];
    g.fillStyle = C.t3; g.textAlign = 'right'; for (let d = 0; d <= ZMAX; d += 100) { const y = y0 + d / ZMAX * hh; g.fillText(d + ' m', x0 - 5, y); }
    const hv = hover['c-col'], hz = hv ? clamp((hv.y - y0) / hh, 0, 1) * ZMAX : null; let html = hz === null ? '' : '<div><span>' + hz.toFixed(0) + ' m down</span></div>';
    defs.forEach((d, k) => { const px = x0 + k * (pw + gap);
      g.strokeStyle = C.grid; g.lineWidth = 1; for (let dd = 0; dd <= ZMAX; dd += 100) { const y = y0 + dd / ZMAX * hh; g.beginPath(); g.moveTo(px, y + 0.5); g.lineTo(px + pw, y + 0.5); g.stroke(); }
      g.fillStyle = C.t2; g.textAlign = 'left'; g.fillText(d[0], px, 8); g.fillStyle = C.t3; g.fillText(d[4] + '–' + d[5], px, 19);
      g.beginPath(); for (let i = 0; i <= 80; i++) { const zz = i / 80 * ZMAX, x = px + clamp((d[3](zz) - d[4]) / (d[5] - d[4]), 0, 1) * pw, y = y0 + zz / ZMAX * hh; if (i) g.lineTo(x, y); else g.moveTo(x, y); } g.strokeStyle = d[2]; g.lineWidth = 2; g.lineJoin = 'round'; g.stroke();
      if (z <= ZMAX) { const x = px + clamp((d[3](z) - d[4]) / (d[5] - d[4]), 0, 1) * pw, y = y0 + z / ZMAX * hh; g.fillStyle = '#0b1622'; g.beginPath(); g.arc(x, y, 6, 0, TAU); g.fill(); g.fillStyle = d[2]; g.beginPath(); g.arc(x, y, 4, 0, TAU); g.fill(); }
      if (hz !== null) html += row(d[2], d[0], d[6](d[3](hz))); });
    if (z <= ZMAX) { const y = y0 + z / ZMAX * hh; g.strokeStyle = 'rgba(233,240,246,.55)'; g.lineWidth = 1; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(x0, y + 0.5); g.lineTo(w - 8, y + 0.5); g.stroke(); g.setLineDash([]); }
    if (hz !== null) { const y = y0 + hz / ZMAX * hh; g.strokeStyle = C.axis; g.beginPath(); g.moveTo(x0, y + 0.5); g.lineTo(w - 8, y + 0.5); g.stroke(); tip('c-col', html); }
  }
  /* light by depth and time: computed from the sun, the moon and the water, not recorded */
  let field = null, fieldAt = -1e9; const FW = 72, FH = 40;
  function luxAt(te, z) { const hour = S.hour0 + te / 3600, el = JM.sunElevation(((hour % 24) + 24) % 24, P.doy, P.lat); return JM.lightAt(z, JM.surfaceLux(el, jelly.set.moon).total, jelly.set.turb); }
  function buildField() {
    if (!field) { field = document.createElement('canvas'); field.width = FW; field.height = FH; } const g = field.getContext('2d'), im = g.createImageData(FW, FH); field.iso = [];
    for (let i = 0; i < FW; i++) { const te = S.te - (1 - i / (FW - 1)) * DAY; for (let j = 0; j < FH; j++) { const v = clamp((Math.log10(Math.max(1e-10, luxAt(te, (j + 0.5) / FH * ZMAX))) + 8) / 13, 0, 1), o = (j * FW + i) * 4; im.data[o] = 8 + 150 * v * v; im.data[o + 1] = 22 + 190 * v; im.data[o + 2] = 44 + 200 * Math.sqrt(v); im.data[o + 3] = 255; }
      let lo = 0, hi = 600; const l0 = luxAt(te, 0); if (l0 < P.isoHi) field.iso.push(0); else { for (let k = 0; k < 24; k++) { const m = (lo + hi) / 2; if (luxAt(te, m) > P.isoHi) lo = m; else hi = m; } field.iso.push(lo); } }
    g.putImageData(im, 0, 0); fieldAt = S.te;
  }
  function drawDvm() {
    const { g, w, h } = fit($('c-dvm')), x0 = 40, ww = w - 50, y0 = 8, hh = h - 30; if (Math.abs(S.te - fieldAt) > 900 || !field) buildField();
    g.imageSmoothingEnabled = true; g.drawImage(field, x0, y0, ww, hh);
    g.fillStyle = C.t3; g.textAlign = 'right'; for (let d = 0; d <= ZMAX; d += 100) g.fillText(d + ' m', x0 - 5, y0 + d / ZMAX * hh);
    g.textAlign = 'center'; for (let k = 0; k <= 4; k++) g.fillText(k === 4 ? 'now' : fmtH(S.hour - (4 - k) * 6), clamp(x0 + ww * k / 4, x0 + 14, x0 + ww - 12), h - 8);
    g.save(); g.beginPath(); g.rect(x0, y0, ww, hh); g.clip();
    g.beginPath(); field.iso.forEach((z, i) => { const x = x0 + i / (FW - 1) * ww, y = y0 + z / ZMAX * hh; if (i) g.lineTo(x, y); else g.moveTo(x, y); }); g.strokeStyle = 'rgba(233,240,246,.7)'; g.lineWidth = 1; g.setLineDash([4, 3]); g.stroke(); g.setLineDash([]);
    g.beginPath(); let f = true, last = null; for (const e of log) { const x = lx(e, x0, ww); if (x < x0) continue; const y = y0 + e.z / ZMAX * hh; if (f) { g.moveTo(x, y); f = false; } else g.lineTo(x, y); last = [x, y]; }
    g.strokeStyle = '#0b1622'; g.lineWidth = 4.5; g.lineJoin = 'round'; g.stroke(); g.strokeStyle = C.s5; g.lineWidth = 2.2; g.stroke();
    const yn = y0 + clamp(-S.p[1] / ZMAX, 0, 1) * hh; g.fillStyle = '#0b1622'; g.beginPath(); g.arc(x0 + ww - 1, yn, 6, 0, TAU); g.fill(); g.fillStyle = C.s5; g.beginPath(); g.arc(x0 + ww - 1, yn, 4, 0, TAU); g.fill(); g.restore();
    const hv = hover['c-dvm']; if (hv && hv.x >= x0 && hv.x <= x0 + ww) { const te = S.te - (x0 + ww - hv.x) / ww * DAY, z = clamp((hv.y - y0) / hh, 0, 1) * ZMAX, e = logAt(hv.x, x0, ww); g.strokeStyle = C.axis; g.lineWidth = 1; g.beginPath(); g.moveTo(hv.x + 0.5, y0); g.lineTo(hv.x + 0.5, y0 + hh); g.stroke();
      tip('c-dvm', '<div><span>' + fmtH(S.hour0 + te / 3600) + ', ' + z.toFixed(0) + ' m</span></div>' + row('#7fb0d8', 'Light there', '10^' + Math.log10(Math.max(1e-10, luxAt(te, z))).toFixed(1) + ' lux') + (e ? row(C.s5, 'The animal was at', e.z.toFixed(0) + ' m') : '')); }
  }
  function drawDial() {
    const c = $('c-dial'), g = c.getContext('2d'); g.clearRect(0, 0, 80, 80); const day = JM.dayness(S.sunEl), a = (S.hour - 6) / 24 * TAU;
    g.save(); g.beginPath(); g.arc(40, 40, 36, 0, TAU); g.clip();
    const gr = g.createLinearGradient(0, 4, 0, 44); gr.addColorStop(0, 'rgb(' + Math.round(lerp(6, 70, day)) + ',' + Math.round(lerp(18, 150, day)) + ',' + Math.round(lerp(40, 235, day)) + ')'); gr.addColorStop(1, 'rgb(' + Math.round(lerp(12, 150, day)) + ',' + Math.round(lerp(30, 200, day)) + ',' + Math.round(lerp(60, 245, day)) + ')'); g.fillStyle = gr; g.fillRect(0, 0, 80, 44);
    g.fillStyle = '#ffd76a'; g.beginPath(); g.arc(40 - Math.cos(a) * 26, 44 - Math.sin(a) * 30, 7, 0, TAU); g.fill();
    g.fillStyle = 'rgba(232,240,250,' + (0.25 + 0.75 * jelly.set.moon) + ')'; g.beginPath(); g.arc(40 + Math.cos(a) * 26, 44 + Math.sin(a) * 30, 5.5, 0, TAU); g.fill();
    g.fillStyle = '#06182a'; g.fillRect(0, 44, 80, 36); g.fillStyle = 'rgba(127,214,255,.5)'; g.fillRect(0, 43, 80, 1.5); g.restore();
    g.strokeStyle = 'rgba(150,190,225,.4)'; g.lineWidth = 2; g.beginPath(); g.arc(40, 40, 36, 0, TAU); g.stroke();
  }

  /* ---- read-outs ---- */
  const set = (id, v, u) => { $(id).innerHTML = v + (u ? '<small>' + u + '</small>' : ''); };
  const meter = (id, frac, text) => { $('m-' + id).style.width = (clamp(frac, 0, 1) * 100).toFixed(1) + '%'; $('o-' + id).textContent = text; };
  function readouts() {
    const cond = S.Rv / (0.2 * jelly.carbonOf(S.D)) * 100, gut = S.G / jelly.gutMax() * 100;
    set('t-pulse', S.alive ? (60 / S.period).toFixed(0) : '0', '/min'); set('t-speed', (S.cyc.speed * 100).toFixed(1), 'cm/s'); set('t-depth', (-S.p[1]).toFixed(-S.p[1] < 20 ? 1 : 0), 'm'); set('t-temp', S.T.toFixed(1), '°C');
    set('t-bell', (S.D * 100).toFixed(1), 'cm'); set('t-gut', gut.toFixed(0), '%'); set('t-res', cond.toFixed(0), '%'); set('t-health', S.alive ? (S.health * 100).toFixed(0) : 'dead', S.alive ? '%' : '');
    $('k-time').textContent = fmtH(S.hour); const el = S.sunEl * 180 / Math.PI; $('k-day').textContent = 'Day ' + (S.day + 1) + ' · ' + (el > 6 ? 'daylight' : el > -0.5 ? 'sun low' : el > -12 ? 'twilight' : 'night');
    if (tab === 'motion') { meter('stride', S.cyc.stride / S.D / 0.6, (S.cyc.stride * 1000).toFixed(0) + ' mm'); meter('coast', S.cyc.coastShare, (S.cyc.coastShare * 100).toFixed(0) + ' %'); meter('froude', S.cyc.froude, (S.cyc.froude * 100).toFixed(0) + ' %'); meter('re', S.Re / 4000, S.Re.toFixed(0)); }
    if (tab === 'body') { meter('hunger', S.hunger, (S.hunger * 100).toFixed(0) + ' %'); meter('lum', S.lum, (S.lum * 100).toFixed(0) + ' %'); meter('gate', S.lumGate, (S.lumGate * 100).toFixed(0) + ' %'); meter('ext', S.ext, (S.ext * 100).toFixed(0) + ' %');
      const o2 = S.resp * 2.33 * 1000 / 24; meter('o2', o2 / 3000, o2.toFixed(0) + ' µL/h'); meter('eat', S.eaten / Math.max(50, S.eaten * 1.15), String(S.eaten)); }
  }

  /* ---- the loop ---- */
  let last = performance.now(), acc5 = 0, slow = 0, fN = 0;
  function sample() {
    const i = sc.at; sc.t[i] = S.tm; sc.q[i] = clamp(S.qm, 0, 1) * 100; sc.th[i] = S.thrust * 1000; sc.rc[i] = S.thrustRecap * 1000; sc.v[i] = S.speed * 100; sc.at = (sc.at + 1) % NSC; sc.n = Math.min(NSC, sc.n + 1);
    if (S.te - lastLog >= 120) { lastLog = S.te; log.push({ te: S.te, hour: S.hour, z: -S.p[1], as: S.assimRate, re: S.resp, gut: S.G / jelly.gutMax() * 100, cond: S.Rv / (0.2 * jelly.carbonOf(S.D)) * 100 }); while (log.length && S.te - log[0].te > DAY) log.shift(); }
  }
  window.__ff = hours => { const n = Math.round(hours * 60); for (let i = 0; i < n * 6; i++) { jelly.step(1 / 60, 600); sample(); } S = jelly.S; };   /* for tests: run the clock forward */
  let xTarget = 0;
  function frame(now) {
    requestAnimationFrame(frame); const real = Math.min(0.05, (now - last) / 1000); last = now; if (document.hidden) return;
    const m = SPEEDS[sp];
    if (!paused) { jelly.step(real * m.M, m.W); S = jelly.S; events(); sample(); stepMates(real * m.M, m.W); }
    xTarget = layer === 0 ? 0 : 1; GFX.st.x += (xTarget - GFX.st.x) * (1 - Math.exp(-real / 0.25)); if (layer) GFX.st.layer = layer; else if (GFX.st.x < 0.02) GFX.st.layer = 0;
    GFX.frame(paused ? 0 : real, now / 1000); placeLabels(); window.FRAMES = (window.FRAMES || 0) + 1;
    const open = innerWidth > 860 || $('panel').classList.contains('on');
    if (open) { if (tab === 'motion') { drawScope(); drawRaster(); drawPhase(); } else if ((fN & 3) === 0) { if (tab === 'body') { drawBudget(); drawStore(); } else { drawCol(); drawDvm(); } } }
    fN++; acc5 += real; if (acc5 > 0.2) { acc5 = 0; readouts(); drawDial(); }
    /* ease the picture down if frames are slow */
    if (!window.TEST) { if (real > 0.034) slow++; else slow = Math.max(0, slow - 2); if (slow > 90 && GFX.st.q > 0.55) { GFX.setQuality(GFX.st.q * 0.82); slow = 0; } }
  }

  /* ---- controls ---- */
  document.querySelectorAll('#layers button').forEach(b => b.addEventListener('click', () => setLayer(+b.dataset.layer)));
  document.querySelectorAll('.tabs button').forEach(b => b.addEventListener('click', () => { tab = b.dataset.tab; document.querySelectorAll('.tabs button').forEach(x => x.setAttribute('aria-selected', String(x === b))); document.querySelectorAll('.pane').forEach(p => p.classList.toggle('on', p.id === 'p-' + tab)); readouts(); }));
  function setSpeed(i) { sp = i; document.querySelectorAll('#speed button').forEach(b => b.setAttribute('aria-pressed', String(+b.dataset.sp === i))); const W = SPEEDS[i].W, l = $('lapse'); l.style.display = W > 1 || i === 0 ? 'block' : 'none'; l.textContent = i === 0 ? 'Slow motion: a quarter of real speed.' : 'Time-lapse: you still see the animal in real time. Its clock, depth, light and digestion run ' + W + ' times faster.'; }
  document.querySelectorAll('#speed button').forEach(b => b.addEventListener('click', () => setSpeed(+b.dataset.sp)));
  function setPaused(p) { paused = p; const b = $('b-play'); b.textContent = p ? '▶' : '❚❚'; b.setAttribute('aria-label', p ? 'Play' : 'Pause'); b.setAttribute('aria-pressed', String(p)); }
  $('b-play').addEventListener('click', () => setPaused(!paused));
  const toggle = (id, fn) => $(id).addEventListener('click', () => { const b = $(id), on = b.getAttribute('aria-pressed') !== 'true'; b.setAttribute('aria-pressed', String(on)); fn(on); });
  toggle('b-touch', on => { touchMode = on; cv.classList.toggle('touching', on); if (on) say('hint', 'Now click the bell. A firm touch lights the whole animal, at night.', 1); });
  toggle('b-lamp', on => { GFX.st.lampOn = on; }); $('b-lamp').setAttribute('aria-pressed', 'true');
  toggle('b-labels', on => { names = on; buildLabels(); });
  toggle('b-sea', on => $('sea').classList.toggle('on', on));
  toggle('b-data', on => $('panel').classList.toggle('on', on)); toggle('b-cap', on => $('cap').classList.toggle('on', on));
  $('b-feed').addEventListener('click', () => { jelly.feed(); say('feed', 'A swarm of copepods drifts through.', 1); });
  const about = $('about'); if (about) { $('b-about').addEventListener('click', () => { about.classList.add('on'); about.querySelector('.x').focus(); }); about.querySelector('.x').addEventListener('click', () => { about.classList.remove('on'); $('b-about').focus(); }); about.addEventListener('click', e => { if (e.target === about) about.classList.remove('on'); }); }
  const sliders = [['temp', 'dT', v => (P.Tsurf + v).toFixed(1) + ' °C'], ['sal', 'dS', v => (P.sal + v).toFixed(1)], ['prey', 'prey', v => '×' + v.toFixed(2)], ['turb', 'turb', v => '×' + v.toFixed(2)], ['flow', 'flow', v => v < 0.03 ? 'still' : '×' + v.toFixed(2)], ['moon', 'moon', v => v < 0.08 ? 'new' : v > 0.92 ? 'full' : (v * 100).toFixed(0) + ' %']];
  function syncSliders() { for (const [id, key, f] of sliders) { const el = $('s-' + id); el.value = jelly.set[key]; $('so-' + id).textContent = f(+el.value); } }
  for (const [id, key, f] of sliders) $('s-' + id).addEventListener('input', e => { jelly.set[key] = +e.target.value; $('so-' + id).textContent = f(+e.target.value); fieldAt = -1e9; });
  /* company: more animals, each with its own pacemakers and body, keeping loosely together */
  const mates = [], MAXM = 11;
  function addMate() {
    if (mates.length >= MAXM) { say('swarm', 'Twelve is as many as this page will draw.', 1); return; }
    const k = mates.length, r = 0.22 + 0.16 * Math.sqrt(k + 1) + 0.1 * Math.random(), a = k * 2.39996 + Math.random() * 0.5, rel = [Math.cos(a) * r, (Math.random() - 0.5) * 0.45, Math.sin(a) * r];
    const off = [S.pm[0] + rel[0], S.pm[1] + rel[1], S.pm[2] + rel[2]], J = JM.make({ seed: (Date.now() + k * 7919) % 99991 + 1, hour: S.hour, depth: Math.max(1.5, -S.p[1] - rel[1]), D: 0.045 + 0.04 * Math.random(), lite: true, off });
    Object.assign(J.set, jelly.set); for (let i = 0; i < 900; i++) J.step(1 / 60, 1); off[0] -= J.S.pm[0]; off[1] -= J.S.pm[1]; off[2] -= J.S.pm[2];
    mates.push({ J, rel }); GFX.addMate(J); syncSwarm();
  }
  function clearMates() { mates.length = 0; GFX.clearMates(); syncSwarm(); }
  function stepMates(dt, W) {
    for (const m of mates) { const J = m.J, s = J.S, b = s.bias; Object.assign(J.set, jelly.set);
      for (let c = 0; c < 3; c++) b[c] = clamp((S.pm[c] + m.rel[c] - s.pm[c] - J.off[c]) * 1.6, -1.3, 1.3);
      b[1] *= 0.5; J.step(dt, W); }
  }
  function syncSwarm() { $('swarm-n').textContent = mates.length ? (mates.length + 1) + ' animals. The panels follow the first.' : 'One animal.'; }
  $('b-add').addEventListener('click', () => { addMate(); if (GFX.view.tdist < 0.75) GFX.view.tdist = 0.75; });
  $('b-swarm').addEventListener('click', () => { const want = Math.min(MAXM, 8); let n = 0; const go = () => { if (mates.length < want && n++ < 12) { addMate(); setTimeout(go, 60); } }; go(); if (GFX.view.tdist < 1.15) GFX.view.tdist = 1.15; });
  $('b-one').addEventListener('click', clearMates);
  function syncHold() { const b = $('b-hold'); b.setAttribute('aria-pressed', String(jelly.set.hold)); b.textContent = jelly.set.hold ? 'Staying near the surface' : 'Following the light down by day'; }
  $('b-hold').addEventListener('click', () => { jelly.set.hold = !jelly.set.hold; syncHold(); fieldAt = -1e9; }); syncHold();
  $('b-reset').addEventListener('click', () => { Object.assign(jelly.set, { dT: 0, dS: 0, prey: 1, turb: 1, moon: 0.85, flow: 0.5 }); syncSliders(); fieldAt = -1e9; });
  $('b-new').addEventListener('click', () => { clearMates(); const keep = Object.assign({}, jelly.set); jelly = JM.make({ seed: (Date.now() % 9973) + 1, hour: S.hour, depth: 12 }); Object.assign(jelly.set, keep); S = jelly.S; window.jelly = jelly; GFX.setJelly(jelly); resetLogs(); fieldAt = -1e9; say('new', 'A new medusa, seven centimetres across.', 1); });
  addEventListener('keydown', e => { if (e.target.tagName === 'INPUT' || e.metaKey || e.ctrlKey) return; if (e.key >= '1' && e.key <= '6') setLayer(+e.key - 1); else if (e.key === ' ') { e.preventDefault(); setPaused(!paused); } else if (e.key === 'Escape') { if (about) about.classList.remove('on'); $('sea').classList.remove('on'); $('b-sea').setAttribute('aria-pressed', 'false'); } });

  /* looking round: drag, wheel, pinch; a tap on the bell is a touch */
  const V = GFX.view, ptrs = new Map(); let moved = 0, pinch = 0;
  cv.addEventListener('pointerdown', e => { cv.setPointerCapture(e.pointerId); ptrs.set(e.pointerId, [e.clientX, e.clientY]); moved = 0; V.idle = 0; cv.classList.add('drag'); if (ptrs.size === 2) { const p = [...ptrs.values()]; pinch = Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]); } });
  cv.addEventListener('pointermove', e => { const p = ptrs.get(e.pointerId); if (!p) return; const dx = e.clientX - p[0], dy = e.clientY - p[1]; p[0] = e.clientX; p[1] = e.clientY; moved += Math.abs(dx) + Math.abs(dy); V.idle = 0;
    if (ptrs.size === 1) { V.taz -= dx * 0.006; V.tpol = clamp(V.tpol - dy * 0.005, 0.12, 3.0); } else if (ptrs.size === 2) { const q = [...ptrs.values()], d = Math.hypot(q[0][0] - q[1][0], q[0][1] - q[1][1]); if (pinch > 0) V.tdist = clamp(V.tdist * pinch / d, 0.1, 4); pinch = d; } });
  const up = e => { if (!ptrs.has(e.pointerId)) return; ptrs.delete(e.pointerId); cv.classList.remove('drag'); if (moved < 6 && e.type === 'pointerup') { const h = GFX.pick(e.clientX, e.clientY); if (h) jelly.touch(h.th, h.s, touchMode ? 1 : 0.45); else if (touchMode) say('miss', 'That missed the bell.', 800); events(); S.ev.length = 0; } };
  cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
  cv.addEventListener('wheel', e => { e.preventDefault(); V.tdist = clamp(V.tdist * Math.exp(e.deltaY * 0.0012), 0.1, 4); V.idle = 0; }, { passive: false });

  /* keep the animal in the clear part of the window */
  function clearArea() { const l = $('left').getBoundingClientRect(), p = $('panel').getBoundingClientRect(), b = $('bar').getBoundingClientRect(), wide = innerWidth > 860;
    GFX.st.off[0] = wide ? (l.right - (innerWidth - p.left)) / 2 : 0; GFX.st.off[1] = wide ? -(innerHeight - b.top) / 2 : ($('layers').getBoundingClientRect().bottom - (innerHeight - b.top)) / 2; }
  addEventListener('resize', clearArea); clearArea(); setTimeout(clearArea, 600);
  setLayer(0); setSpeed(1); syncSliders(); readouts(); if (reduce) setPaused(true);
  requestAnimationFrame(frame);
})();
