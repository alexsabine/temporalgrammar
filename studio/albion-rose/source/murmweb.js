const { chromium } = require('playwright'); const fs = require('fs'); const N = +(process.argv[2] || 12), OUT = process.argv[3] || 'mw', DSF = +(process.argv[4] || 1);
(async () => { const b = await chromium.launch({ args: ['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1400, height: 1100 }, deviceScaleFactor: DSF }); const e = []; p.on('pageerror', x => e.push(x.message.slice(0, 200))); p.on('console', m => { if (m.type() === 'error') e.push(m.text().slice(0, 200)); });
  await p.addInitScript(() => { let now = 0, q = [], id = 0; const base = Date.now(); performance.now = () => now; Date.now = () => base + now; window.requestAnimationFrame = f => { q.push([++id, f]); return id; }; window.cancelAnimationFrame = i => { q = q.filter(x => x[0] !== i); }; window.__tick = (ms, n) => { for (let j = 0; j < n; j++) { now += ms; const c = q; q = []; for (const x of c) { try { x[1](now); } catch (err) {} } } }; });
  await p.goto('http://localhost:8765/murmuration.html', { waitUntil: 'load' }); await p.waitForTimeout(1500); await p.evaluate(() => __tick(1000 / 30, 5));
  const h = await p.$('#sky'); for (let w = 0; w < 240; w += 30) await p.evaluate(() => __tick(1000 / 30, 30));
  fs.mkdirSync(OUT, { recursive: true }); const on = Math.round(N * .3);
  for (let i = 0; i < N; i++) { if (i === on) await p.evaluate(g => MURMURATION.web(true, g), DSF > 1 ? 3.2 : 2); await p.evaluate(() => __tick(1000 / 24, 1)); await h.screenshot({ path: OUT + '/' + String(i).padStart(4, '0') + '.jpg', type: 'jpeg', quality: 93 }); }
  console.log('done', e.slice(0, 4)); await b.close(); })();
