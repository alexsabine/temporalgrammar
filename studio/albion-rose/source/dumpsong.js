const { chromium } = require('playwright'); const fs = require('fs');
(async () => { const b = await chromium.launch({ args: ['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'] }); const p = await b.newPage();
  await p.addInitScript(() => { window.__TEST = true; }); await p.route(/fonts\.(googleapis|gstatic)\.com/, r => r.abort()); await p.route('**/three*.min.js', r => r.request().url().startsWith('http://localhost') ? r.continue() : r.fulfill({ path: '/home/user/Phoenix-1-/MUSEUM/studio/vendor/three-0.158.0.min.js' }));
  await p.goto('http://localhost:8765/whale.html', { waitUntil: 'load' }); await p.waitForTimeout(2000);
  const d = await p.evaluate(() => ({ units: Array.from(WHALE.song).map(u => ({ id: u.id, name: u.name, dur: u.dur, loud: u.loud, contour: u.contour, timbre: u.timbre, vib: u.vib })), sequence: WHALE.song.sequence.slice(0, 20) }));
  fs.writeFileSync('v5/whalesong.json', JSON.stringify(d)); console.log(d.units.map(u => [u.id, u.name, u.dur, u.contour[0], u.contour[u.contour.length - 1]])); console.log(d.sequence.slice(0, 8).map(s => [s.frame, s.unit])); await b.close(); })();
