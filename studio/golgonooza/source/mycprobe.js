const { chromium } = require('playwright');
(async () => { const b = await chromium.launch({ args: ['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'] });
  const p = await (await b.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 2 })).newPage(); p.on('pageerror', e => console.log('ERR', e.message));
  await p.route(/fonts\.(googleapis|gstatic)\.com/, r => r.abort());
  await p.goto('file:///home/user/temporalgrammar/mycelium.html?seed=3&t=3&hold'); await p.waitForTimeout(5000);
  const info = await p.evaluate(() => { MYCPAGE.step(600); const W = MYCPAGE.W; const ks = {}; for (const e of W.log) ks[e.k] = (ks[e.k] || 0) + 1; const fus = W.log.filter(e => /fus/.test(e.k)).slice(-5); return { t: W.t, ks, fus, cam: MYCPAGE.CAM, proj: MYCPAGE.project.length, p0: (() => { try { return MYCPAGE.project([10, 10, 0]); } catch (e) { try { return MYCPAGE.project(10, 10, 0); } catch (e2) { return String(e2); } } })(), bb: document.querySelector('#view').getBoundingClientRect().toJSON() }; });
  console.log(JSON.stringify(info)); await p.waitForTimeout(1500); await p.screenshot({ path: 'myc/probe.png', clip: await p.locator('#view').boundingBox() }); await b.close(); })();
