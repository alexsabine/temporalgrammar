const { chromium } = require('playwright'); const fs = require('fs');
const [name, n, f0, f1, viewJSON] = [process.argv[2], +process.argv[3], +process.argv[4], +process.argv[5], process.argv[6]];
const V = JSON.parse(viewJSON); const ez = u => u * u * (3 - 2 * u);
(async () => { const b = await chromium.launch({ args: ['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1280, height: 720 } }); const e = []; p.on('pageerror', x => e.push(x.message.slice(0, 200)));
  await p.addInitScript(() => { window.__TEST = true; }); await p.route(/fonts\.(googleapis|gstatic)\.com/, r => r.abort());
  await p.route('**/three*.min.js', r => r.request().url().startsWith('http://localhost') ? r.continue() : r.fulfill({ path: '/home/user/Phoenix-1-/MUSEUM/studio/vendor/three-0.158.0.min.js' }));
  await p.goto('http://localhost:8765/whale.html', { waitUntil: 'load' }); await p.waitForTimeout(2500); fs.mkdirSync(name, { recursive: true }); const t0 = Date.now();
  for (let i = 0; i < n; i++) { const u = i / (n - 1), v = Object.assign({}, V.base); for (const k in V.from || {}) v[k] = V.from[k] + (V.to[k] - V.from[k]) * ez(u);
    await p.evaluate(([f, v]) => __clay.shot(f, v), [Math.round(f0 + (f1 - f0) * u), v]); await p.screenshot({ path: name + '/' + String(i).padStart(4, '0') + '.jpg', type: 'jpeg', quality: 92, timeout: 180000 }); }
  console.log(name, 'done', (Date.now() - t0) / 1000, e.slice(0, 3)); await b.close(); })();
