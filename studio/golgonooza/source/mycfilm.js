const { chromium } = require('playwright'); const fs = require('fs');
(async () => { const b = await chromium.launch({ args: ['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'] });
  const p = await (await b.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1.25 })).newPage(); p.on('pageerror', e => console.log('ERR', e.message));
  await p.route(/fonts\.(googleapis|gstatic)\.com/, r => r.abort());
  await p.goto('file:///home/user/temporalgrammar/mycelium.html?seed=3&t=2&hold'); await p.waitForTimeout(5000);
  await p.evaluate(() => { for (const s of ['.read', '.tip', '.say', '.hand']) for (const e of document.querySelectorAll(s)) e.style.visibility = 'hidden'; window.__C0 = MYCPAGE.CAM.C.slice(); window.__T0 = MYCPAGE.CAM.T.slice(); window.__v0 = MYCPAGE.CAM.voff; });
  const clip = await p.locator('#view').boundingBox(); const meta = []; let n = 0;
  const shot = async (extra) => { await p.waitForTimeout(200); await p.screenshot({ path: 'myc/' + String(n).padStart(4, '0') + '.jpg', type: 'jpeg', quality: 92, clip }); meta.push(await p.evaluate((extra) => { const W = MYCPAGE.W, c = {}; for (const e of W.log) c[e.k] = (c[e.k] || 0) + 1; return Object.assign({ t: W.t, b: c.b || 0, f: c.f || 0, ino: MYCPAGE.project(7.4, 9.4, 0), blk: MYCPAGE.project(14.3, 11.6, 0) }, extra); }, extra)); n++; };
  for (let i = 0; i < 100; i++) { await p.evaluate(() => MYCPAGE.step(9)); await shot({}); }
  const tgt = await p.evaluate(() => { const W = MYCPAGE.W; const fs = W.log.filter(e => e.k === 'f' && Math.hypot(e.x - 10.5, e.y - 10.3) < 3.2); const e = fs[Math.floor(fs.length * .6)] || W.log.filter(e => e.k === 'f').pop(); return [e.x, e.y, fs.length]; }); console.log('fusion', tgt);
  for (let i = 1; i <= 60; i++) { const u = i / 60, s = u * u * (3 - 2 * u);
    await p.evaluate(([s, x, y]) => { const C = MYCPAGE.CAM, k = 1 - .72 * s, T = [__T0[0] + (x - __T0[0]) * s, __T0[1] + (y - __T0[1]) * s, 0]; C.T = T; C.C = [T[0] + (__C0[0] - __T0[0]) * k, T[1] + (__C0[1] - __T0[1]) * k, (__C0[2] - __T0[2]) * k]; C.voff = __v0 * (1 - s); }, [s, tgt[0], tgt[1]]);
    await shot({ fus: await p.evaluate(([x, y]) => MYCPAGE.project(x, y, 0), [tgt[0], tgt[1]]) }); }
  for (let i = 0; i < 24; i++) { await p.evaluate(() => MYCPAGE.step(2)); await shot({ fus: await p.evaluate(([x, y]) => MYCPAGE.project(x, y, 0), [tgt[0], tgt[1]]) }); }
  fs.writeFileSync('myc/meta.json', JSON.stringify({ clip, meta, tgt })); console.log('done', n); await b.close(); })();
