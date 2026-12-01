// render Held at 12 fps in 10-second chunks; worker k of n takes every n-th chunk and skips finished ones
const { chromium } = require('playwright'); const fs = require('fs'); const { spawn } = require('child_process');
const [k, n] = [+process.argv[2], +process.argv[3]], TOTALF = 5301, CH = 120, DIR = __dirname + '/held/';
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }); const p = await b.newPage({ viewport: { width: 1280, height: 720 } }); p.setDefaultTimeout(300000);
  await p.addInitScript(() => { window.__TEST = { budget: 8e5 }; });
  await p.route('**/three.min.js', r => r.fulfill({ body: fs.readFileSync('/home/user/Phoenix-1-/MUSEUM/studio/vendor/three-0.158.0.min.js', 'utf8'), contentType: 'application/javascript' }));
  await p.goto('file:///home/user/care/index.html'); await p.waitForTimeout(2500); await p.addStyleTag({ content: '*{transition:none!important;animation:none!important}#bar,#start,#sheet,#fail{display:none!important}#sub{bottom:38px!important}' });
  for (let c = k; c * CH < TOTALF; c += n) { const out = DIR + String(c).padStart(3, '0') + '.mp4'; if (fs.existsSync(out)) continue; const t0 = Date.now();
    const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', '12', '-c:v', 'png', '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '14', '-pix_fmt', 'yuv420p', '-g', '12', '-f', 'mp4', out + '.part'], { stdio: ['pipe', 'inherit', 'inherit'] });
    for (let f = c * CH; f < Math.min(TOTALF, (c + 1) * CH); f++) { await p.evaluate(s => { PIECE.seek(s); }, (f + .5) / 12); const png = await p.screenshot({ type: 'png' }); if (!ff.stdin.write(png)) await new Promise(r => ff.stdin.once('drain', r)); }
    ff.stdin.end(); await new Promise(r => ff.on('close', r)); fs.renameSync(out + '.part', out); console.log('chunk', c, ((Date.now() - t0) / 1000 / CH).toFixed(2) + ' s/frame'); }
  await b.close(); console.log('WORKER DONE', k);
})();
