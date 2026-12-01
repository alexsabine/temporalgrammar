const { chromium } = require('playwright');
(async () => { const b = await chromium.launch({ args: ['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'] });
  for (const u of ['museum/wool-cell.html', 'museum/ink-blanket.html']) { const p = await b.newPage({ viewport: { width: 960, height: 540 } }); const e = []; p.on('pageerror', x => e.push(x.message.slice(0, 100)));
    await p.addInitScript(() => { let now = 0, q = [], id = 0; const base = Date.now(); performance.now = () => now; Date.now = () => base + now; window.requestAnimationFrame = f => { q.push([++id, f]); return id; }; window.cancelAnimationFrame = i => { q = q.filter(x => x[0] !== i); }; window.__tick = (ms, n) => { for (let j = 0; j < n; j++) { now += ms; const c = q; q = []; for (const x of c) { try { x[1](now); } catch (err) {} } } }; });
    await p.route(/fonts\.(googleapis|gstatic)\.com/, r => r.abort()); await p.route('**/three*.min.js', r => r.request().url().startsWith('http://localhost') ? r.continue() : r.fulfill({ path: '/home/user/Phoenix-1-/MUSEUM/studio/vendor/three-0.158.0.min.js' }));
    const t0 = Date.now(); try { await p.goto('http://localhost:8765/' + u, { waitUntil: 'load', timeout: 60000 }); await p.waitForTimeout(3000);
      for (let i = 0; i < 3; i++) { const t1 = Date.now(); await p.evaluate(() => __tick(1000 / 24, 1)); await p.screenshot({ path: 't3d_' + u.split('/')[1].split('.')[0] + i + '.jpg', type: 'jpeg', quality: 90, timeout: 40000 }); console.log(u, i, 'ms', Date.now() - t1); } } catch (x) { console.log(u, 'ERR', String(x).slice(0, 200)); }
    console.log(u, 'total', Date.now() - t0, e); await p.close(); }
  await b.close(); })();
