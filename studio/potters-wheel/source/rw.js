// render the Potter's Wheel film, one chapter per file, at 12 fps; worker k of n takes every n-th chapter and skips finished ones
const { chromium } = require('playwright'); const fs = require('fs'); const { spawn } = require('child_process');
const [k, n] = [+process.argv[2], +process.argv[3]], DIR = __dirname + '/wheel/', FPS = 12;
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }); const p = await b.newPage({ viewport: { width: 1280, height: 720 } }); p.setDefaultTimeout(600000);
  await p.addInitScript(() => { window.__TEST = { budget: 8e5 }; });
  await p.route('**/potters-wheel.html', async r => { let s = fs.readFileSync('/home/user/Phoenix-1-/MUSEUM/studio/potters-wheel.html', 'utf8'); const a = 'film: { start:'; if (s.split(a).length !== 2) throw new Error('hook'); s = s.replace(a, 'film: { step: dt => { film.playing = true; draw(dt); renderer.getContext().finish(); return film.t; }, info: () => ({ total: film.total, ch: film.ch.map(c => ({ id: c.id, t0: c.t0, D: c.D, lead: c.lead, dur: c.dur })) }), start:'); r.fulfill({ body: s, contentType: 'text/html' }); });
  await p.goto('file:///home/user/Phoenix-1-/MUSEUM/studio/potters-wheel.html'); await p.waitForTimeout(3000);
  await p.evaluate(() => { PIECE.film.start(0); }); await p.addStyleTag({ content: '*{transition:none!important;animation:none!important}#mback,#start,.sheet,#fbar{display:none!important}' });
  const info = await p.evaluate(() => PIECE.film.info()); fs.writeFileSync(DIR + 'info.json', JSON.stringify(info));
  for (let c = 0; c < info.ch.length; c++) { const out = DIR + String(c).padStart(2, '0') + '.mp4'; if (fs.existsSync(out)) continue; try { fs.closeSync(fs.openSync(out + '.claim', 'wx')); } catch (e) { continue; } const t0 = Date.now(), N = Math.round(info.ch[c].D * FPS);
    await p.evaluate(ci => { PIECE.film.seek(ci, 0); }, c);
    const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'png', '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '14', '-pix_fmt', 'yuv420p', '-g', '12', '-f', 'mp4', out + '.part'], { stdio: ['pipe', 'inherit', 'inherit'] });
    for (let f = 0; f < N; f++) { await p.evaluate(dt => { PIECE.film.step(dt); }, f === 0 ? 0 : 1 / FPS); const png = await p.screenshot({ type: 'png' }); if (!ff.stdin.write(png)) await new Promise(r => ff.stdin.once('drain', r)); }
    ff.stdin.end(); await new Promise(r => ff.on('close', r)); fs.renameSync(out + '.part', out); console.log('chapter', c, N, ((Date.now() - t0) / 1000 / N).toFixed(2) + ' s/frame'); break; }
  await b.close(); console.log('WORKER DONE', k);
})();
