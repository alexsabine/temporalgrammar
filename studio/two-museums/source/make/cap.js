/* frame-accurate capture: virtual time, one screenshot per film frame */
const { chromium } = require('playwright'); const fs = require('fs');
const VCLOCK = () => { let now = performance.now(); const q = new Map(); let id = 1; performance.now = () => now; window.requestAnimationFrame = f => { q.set(id, f); return id++; }; window.cancelAnimationFrame = i => q.delete(i);
  window.__tick = ms => { now += ms; const run = [...q.values()]; q.clear(); run.forEach(f => { try { f(now); } catch (e) { console.error(e); } }); }; };
module.exports = async function film(opts, script) { const b = await chromium.launch({ args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: opts.w || 1280, height: opts.h || 720 } }); const errs = []; p.on('pageerror', e => errs.push(String(e))); await p.addInitScript(VCLOCK);
  await p.goto(opts.url); await p.waitForTimeout(opts.settle || 3000); let n = opts.start || 0; fs.mkdirSync(opts.out, { recursive: true });
  const FPS = 12, shoot = async (secs, o) => { o = o || {}; const frames = Math.round(secs * FPS), sub = o.sub || 2; for (let i = 0; i < frames; i++) { if (o.each) await o.each(i, frames); for (let k = 0; k < sub; k++) await p.evaluate(ms => window.__tick(ms), 1000 / FPS / sub); const path = opts.out + '/' + String(n++).padStart(5, '0') + '.jpg'; if (o.sel) await p.locator(o.sel).first().screenshot({ path, type: 'jpeg', quality: 90 }); else await p.screenshot({ path, type: 'jpeg', quality: 90 }); } };
  const warm = async (ticks, ms) => { for (let i = 0; i < ticks; i++) await p.evaluate(ms => window.__tick(ms), ms || 50); };
  await script(p, shoot, warm); await b.close(); return { frames: n, errs }; };
