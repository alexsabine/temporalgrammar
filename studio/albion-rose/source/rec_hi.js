const { chromium } = require('playwright'); const fs = require('fs');
const [name, url, warm, k, n] = [process.argv[2], process.argv[3], +process.argv[4], +process.argv[5], +process.argv[6]];
(async () => { const b = await chromium.launch({ args: ['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1400, height: 1100 }, deviceScaleFactor: 2 });
  await p.addInitScript(() => { let now = 0, q = [], id = 0; const base = Date.now();
    performance.now = () => now; Date.now = () => base + now;
    window.requestAnimationFrame = f => { q.push([++id, f]); return id; }; window.cancelAnimationFrame = i => { q = q.filter(x => x[0] !== i); };
    window.__tick = (ms, times) => { for (let j = 0; j < times; j++) { now += ms; const c = q; q = []; for (const x of c) { try { x[1](now); } catch (e) { console.error(e); } } } }; });
  await p.goto('http://localhost:8765/' + url, { waitUntil: 'load' }); await p.waitForTimeout(1500);
  await p.evaluate(w => __tick(1000 / 30, w), 5);
  const h = await p.evaluateHandle(() => { let best = null, a = 0; document.querySelectorAll('canvas').forEach(c => { const q = c.getBoundingClientRect(); if (q.width * q.height > a) { a = q.width * q.height; best = c; } }); return best; });
  for (let w = 0; w < warm; w += 30) await p.evaluate(() => __tick(1000 / 30, 30));
  fs.mkdirSync(name, { recursive: true }); const t0 = Date.now();
  for (let i = 0; i < n; i++) { await p.evaluate(k => __tick(1000 / 24, k), k); await h.asElement().screenshot({ path: name + '/' + String(i).padStart(4, '0') + '.jpg', type: 'jpeg', quality: 92 }); }
  console.log(name, 'done', (Date.now() - t0) / 1000); await b.close(); })();
