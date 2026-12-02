const { chromium } = require('playwright'); const fs = require('fs');
const EVERY = +(process.argv[2] || 1), OUT = process.argv[3] || 'ball';
(async () => { const b = await chromium.launch({ args: ['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1280, height: 720 } }); const e = []; p.on('pageerror', x => e.push(x.message.slice(0, 200)));
  await p.addInitScript(() => { let now = 0, q = [], id = 0; const base = Date.now(); performance.now = () => now; Date.now = () => base + now; window.requestAnimationFrame = f => { q.push([++id, f]); return id; }; window.cancelAnimationFrame = i => { q = q.filter(x => x[0] !== i); }; window.__tick = (ms, n) => { for (let j = 0; j < n; j++) { now += ms; const c = q; q = []; for (const x of c) { try { x[1](now); } catch (err) { console.error(err); } } } }; });
  await p.route(/fonts\.(googleapis|gstatic)\.com/, r => r.abort()); await p.route('**/three*.min.js', r => r.request().url().startsWith('http://localhost') ? r.continue() : r.fulfill({ path: '/home/user/Phoenix-1-/MUSEUM/studio/vendor/three-0.158.0.min.js' }));
  await p.route('**/museum/clay-studio.html', r => { let h = fs.readFileSync('/home/user/temporalgrammar/museum/clay-studio.html', 'utf8'); const k = h.lastIndexOf('})();', h.indexOf('<a id="mback"')); h = h.slice(0, k) + 'window.__S = { get piece() { return piece; }, cam, GLAZES, fire, toShelf, shelf, SLOT, sync, KX, DESK, KZ };\n' + h.slice(k); r.fulfill({ body: h, contentType: 'text/html' }); });
  await p.goto('http://localhost:8765/museum/clay-studio.html', { waitUntil: 'load' }); await p.waitForTimeout(2500);
  await p.evaluate(() => { __tick(1000 / 24, 6);
    const cv = document.querySelector('canvas'); (function hide(el) { for (const ch of [...el.children]) { if (ch === cv) continue; if (ch.contains(cv)) hide(ch); else if (ch.tagName !== 'SCRIPT' && ch.tagName !== 'STYLE') ch.style.setProperty('display', 'none', 'important'); } })(document.body);
    const { cam, GLAZES, fire, toShelf, shelf, SLOT, sync, KX, DESK, KZ } = __S; if (!__S.piece) document.getElementById('lump').click(); __tick(1000 / 24, 4); const piece = __S.piece;
    let seed = 12345; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647, ez = u => { u = Math.max(0, Math.min(1, u)); return u * u * (3 - 2 * u); }, mix = (a, b, u) => a + (b - a) * u;
    const cl = piece.clay, n = cl.n, V = cl.update(), r = Math.cbrt(3 * V / (4 * Math.PI)), cy = r;
    // the sphere's pattern: cells in the colours of the print, with cream seams, and finer cells inside some
    const G = name => { const c = new THREE.Color(GLAZES.find(g => g[0] === name)[1]); return [c.r, c.g, c.b]; };
    const PAL = [G('Shino'), G('Iron yellow'), G('Chrome-tin pink'), G('Oxblood'), G('Cobalt'), G('Chun blue'), G('Honey'), G('Shino'), G('Iron yellow'), G('Chrome-tin pink')], WHITE = G('Tin white');
    const fib = (N, j) => { const s = []; for (let i = 0; i < N; i++) { const z = 1 - 2 * (i + .5) / N, a = i * 2.39996 + j, q = Math.sqrt(1 - z * z); s.push([Math.cos(a) * q + (rnd() - .5) * .25, z + (rnd() - .5) * .25, Math.sin(a) * q + (rnd() - .5) * .25]); } return s.map(v => { const l = Math.hypot(...v); return [v[0] / l, v[1] / l, v[2] / l]; }); };
    const S1 = fib(46, 0), S2 = fib(420, 1.7), colOf = S1.map(() => PAL[Math.floor(rnd() * PAL.length)]), fine = S1.map(() => rnd() < .4), order = S1.map((_, i) => i).sort(() => rnd() - .5), when = []; order.forEach((c, k) => when[c] = k);
    let cell = null, seam = null;
    function plan() { cell = new Int16Array(n); seam = new Uint8Array(n); const pos = cl.pos; for (let i = 0; i < n; i++) { let x = pos[i * 3], y = pos[i * 3 + 1] - cy, z = pos[i * 3 + 2]; const l = Math.hypot(x, y, z) || 1; x /= l; y /= l; z /= l; let d1 = -2, d2 = -2, c1 = 0; for (let k = 0; k < S1.length; k++) { const d = x * S1[k][0] + y * S1[k][1] + z * S1[k][2]; if (d > d1) { d2 = d1; d1 = d; c1 = k; } else if (d > d2) d2 = d; }
        cell[i] = c1; seam[i] = d1 - d2 < .022 ? 1 : 0; if (!seam[i] && fine[c1]) { let e1 = -2, e2 = -2; for (let k = 0; k < S2.length; k++) { const d = x * S2[k][0] + y * S2[k][1] + z * S2[k][2]; if (d > e1) { e2 = e1; e1 = d; } else if (d > e2) e2 = d; } if (e1 - e2 < .0045) seam[i] = 1; } } }
    function glaze(i, rgb) { cl.col[i * 3] = rgb[0]; cl.col[i * 3 + 1] = rgb[1]; cl.col[i * 3 + 2] = rgb[2]; cl.m[i * 4] = 1; }
    const K = [KX + .6, DESK + 2.5, KZ + 1]; let slot = null;
    function camSet(t, d, yaw, pitch) { cam.to.set(t[0], t[1], t[2]); cam.distTo = d; cam.yaw = yaw; cam.pitch = pitch; }
    window.__dir = f => {
      if (f < 168) { // shaping: the studio's own press, pull and smooth, wherever the lump is not yet round
        const pos = cl.pos, g = f < 20 ? .012 : f < 140 ? .04 : .12; for (let i = 0; i < n; i++) { const x = pos[i * 3], y = pos[i * 3 + 1] - cy, z = pos[i * 3 + 2], d = Math.hypot(x, y, z) || 1, k = 1 + (r / d - 1) * g; pos[i * 3] = x * k; pos[i * 3 + 1] = Math.max(0, cy + y * k); pos[i * 3 + 2] = z * k; }
        cl.update(); sync(piece); camSet([0, cy, 0], mix(9.5, 7.2, ez(f / 168)), mix(.2, 1.5, f / 168), mix(.36, .28, f / 168)); }
      else if (f < 408) { if (f === 168) plan(); const u = f - 168; // glazing: a white coat from the top down, then the cells one at a time
        if (u < 44) { const pos = cl.pos, top = 2 * r * (1 - u / 40), prev = 2 * r * (1 - (u - 1) / 40); for (let i = 0; i < n; i++) { const y = pos[i * 3 + 1]; if (y >= top - .02 && y < prev + .02) glaze(i, WHITE); } }
        else { const k0 = Math.floor((u - 44) / 4.2), k1 = Math.floor((u - 43) / 4.2); if (k1 !== k0 || u === 44) { const kk = u === 44 ? 0 : k1; for (let i = 0; i < n; i++) if (when[cell[i]] === kk && !seam[i]) glaze(i, colOf[cell[i]]); } }
        sync(piece, true); camSet([0, cy, 0], mix(7.2, 6.4, ez(u / 240)), 1.5 + u / 240 * 2.6, mix(.28, .42, Math.sin(u / 240 * Math.PI))); }
      else if (f < 648) { const u = f - 408; if (u === 0) { for (let i = 0; i < n; i++) if (cl.m[i * 4] < .5) glaze(i, WHITE); sync(piece, true); const t = document.getElementById('temp'); t.value = 1230; t.dispatchEvent(new Event('input')); fire(); }
        const a = ez(u / 36) * (1 - ez((u - 196) / 40)); camSet([mix(0, K[0], a), mix(cy, K[1], a), mix(0, K[2], a)], mix(6.4, mix(13, 10.5, u / 240), a), mix(4.1 - 6.2832, .5, a), mix(.3, .2, a)); }
      else { const u = f - 648; if (u === 56) { const i = shelf.indexOf(null); slot = SLOT(i < 0 ? 0 : i); toShelf(true); }
        if (u < 56) camSet([0, cy, 0], mix(6.4, 5.4, ez(u / 56)), -2.18 + u * .012, .3); else { const a = ez((u - 56) / 54); camSet([mix(0, slot.x, a), mix(cy, slot.y + .9, a), mix(0, slot.z, a)], mix(5.4, mix(7.5, 5.2, ez((u - 100) / 70)), a), mix(-2.18 + 56 * .012, 0, a), mix(.3, .12, a)); } } }; });
  fs.mkdirSync(OUT, { recursive: true }); const t0 = Date.now();
  for (let f = 0; f < 818; f++) { await p.evaluate(f => { __dir(f); __tick(1000 / 24, 1); }, f); if (f % EVERY === 0) await p.screenshot({ path: OUT + '/' + String(Math.floor(f / EVERY)).padStart(4, '0') + '.jpg', type: 'jpeg', quality: 92, timeout: 120000 }); }
  console.log('done', (Date.now() - t0) / 1000, e.slice(0, 5), await p.evaluate(() => JSON.stringify(PIECE.state()).slice(0, 300))); await b.close(); })();
