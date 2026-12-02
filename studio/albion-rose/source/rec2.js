const { chromium } = require('playwright'); const fs = require('fs');
const VT = () => { let now = 0, q = [], id = 0; const base = Date.now(); performance.now = () => now; Date.now = () => base + now;
  window.requestAnimationFrame = f => { q.push([++id, f]); return id; }; window.cancelAnimationFrame = i => { q = q.filter(x => x[0] !== i); };
  window.__tick = (ms, times) => { for (let j = 0; j < times; j++) { now += ms; const c = q; q = []; for (const x of c) { try { x[1](now); } catch (e) {} } } }; };
(async () => { const b = await chromium.launch({ args: ['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'] });
  const which = process.argv[2];
  if (which === 'hero') { const p = await b.newPage({ viewport: { width: 1280, height: 923 } }); await p.addInitScript(VT); await p.goto('file:///home/user/albionrose/index.html'); await p.waitForTimeout(1500); await p.addStyleTag({ content: '.top{display:none}' });
    await p.evaluate(() => __tick(1000 / 24, 30)); fs.mkdirSync('hero', { recursive: true });
    const r = await p.evaluate(() => { const q = document.getElementById('ball').getBoundingClientRect(); return { x: q.x + q.width / 2, y: q.y + q.height / 2 }; });
    for (let i = 0; i < 400; i++) { // a hand gives it two pushes part-way through
      if (i === 150 || i === 205) { await p.mouse.move(r.x - 60, r.y + 10); await p.mouse.down(); }
      if ((i > 150 && i < 158) || (i > 205 && i < 215)) await p.mouse.move(r.x - 60 + (i - (i < 200 ? 150 : 205)) * 16, r.y + 10 - (i - (i < 200 ? 150 : 205)) * 3);
      if (i === 158 || i === 215) await p.mouse.up();
      await p.evaluate(() => __tick(1000 / 24, 1)); await p.screenshot({ path: 'hero/' + String(i).padStart(4, '0') + '.jpg', type: 'jpeg', quality: 92, clip: { x: 18, y: 0, width: 1244, height: 700 } }); } }
  else { const p = await b.newPage({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 3 }); await p.addInitScript(VT); await p.goto('file:///home/user/albionrose/index.html'); await p.waitForTimeout(1500);
    await p.evaluate(() => document.getElementById('simCross').scrollIntoView({ block: 'center' })); await p.waitForTimeout(500); await p.evaluate(() => __tick(1000 / 24, 10)); fs.mkdirSync('cross', { recursive: true }); const h = await p.$('#simCross');
    for (let i = 0; i < 400; i++) { await p.evaluate(() => __tick(1000 / 24, 1)); await h.screenshot({ path: 'cross/' + String(i).padStart(4, '0') + '.jpg', type: 'jpeg', quality: 92 }); } }
  console.log(which, 'done'); await b.close(); })();
