const { chromium } = require('playwright'); const fs = require('fs');
// usage: node piece.js <wool|inkdead|inkliving> <outdir> <frames json: [[simFrame, yaw, pitch, zoom], ...]>
const [which, OUT, spec] = [process.argv[2], process.argv[3], JSON.parse(fs.readFileSync(process.argv[4], 'utf8'))];
(async () => { const b = await chromium.launch({ args: ['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1280, height: 720 } }); const e = []; p.on('pageerror', x => e.push(x.message.slice(0, 200)));
  await p.addInitScript(() => { window.__TEST = true; });
  await p.route(/fonts\.(googleapis|gstatic)\.com/, r => r.abort()); await p.route('**/three*.min.js', r => r.request().url().startsWith('http://localhost') ? r.continue() : r.fulfill({ path: '/home/user/Phoenix-1-/MUSEUM/studio/vendor/three-0.158.0.min.js' }));
  const file = which === 'wool' ? 'wool-cell.html' : 'ink-blanket.html';
  await p.route('**/museum/' + file, r => { let h = fs.readFileSync('/home/user/temporalgrammar/museum/' + file, 'utf8'); if (which !== 'wool') h = h.replace("if(TEST){ setMode('dead',true);", "if(TEST){ setMode('" + (which === 'inkliving' ? 'living' : 'dead') + "',true);"); r.fulfill({ body: h, contentType: 'text/html' }); });
  await p.goto('http://localhost:8765/museum/' + file, { waitUntil: 'load' }); await p.waitForTimeout(2500);
  await p.evaluate(() => { const cv = document.querySelector('canvas'); (function hide(el) { for (const ch of [...el.children]) { if (ch === cv) continue; if (ch.contains(cv)) hide(ch); else if (ch.tagName !== 'SCRIPT' && ch.tagName !== 'STYLE') ch.style.setProperty('display', 'none', 'important'); } })(document.body); });
  fs.mkdirSync(OUT, { recursive: true }); const t0 = Date.now();
  for (let i = 0; i < spec.length; i++) { const [f, yaw, pitch, zoom] = spec[i]; await p.evaluate(([f, yaw, pitch, zoom]) => __clay.shot(f, { yaw, pitch, zoom }), [f, yaw, pitch, zoom]); await p.screenshot({ path: OUT + '/' + String(i).padStart(4, '0') + '.jpg', type: 'jpeg', quality: 92, timeout: 120000 }); }
  console.log(which, 'done', (Date.now() - t0) / 1000, e.slice(0, 3)); await b.close(); })();
