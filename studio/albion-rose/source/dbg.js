const { chromium } = require('playwright');
(async () => { const b = await chromium.launch({ args: ['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1400, height: 1100 } }); p.on('pageerror', x => console.log('PE', x.message.slice(0, 300))); p.on('console', m => console.log('C', m.type(), m.text().slice(0, 300)));
  await p.goto('http://localhost:8765/murmuration.html', { waitUntil: 'load' }); await p.waitForTimeout(3000);
  console.log(await p.evaluate(() => { const M = window.MURMURATION; M.web(true, 6); const S = M.S; let links = 0; for (let i = 0; i < S.n; i++) links += S.nc[i]; return { n: S.n, links, hasWeb: !!document.getElementById('web'), nb0: Array.from(S.nb.slice(0, 7)) }; }));
  await p.waitForTimeout(3000); await (await p.$('#sky')).screenshot({ path: 'dbg.jpg', type: 'jpeg' }); await b.close(); })();
