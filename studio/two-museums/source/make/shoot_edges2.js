/* film 2: frame-accurate capture with a virtual clock. node shoot.js blake|jooles|park */
const { chromium } = require('playwright'); const fs = require('fs'); const D = require('./dur.json'); const site = process.argv[2];
const PAD = { open1: 1.5, open2: 1.6, gate: 1.2, tent: 1.1, hybrid: 1.5, checker: 1.5, ames: 1.2, drum: 1.5, hall: 1.2, laser: 4.2, evo1: 1.3, evo2: 1.6, evo3: 1.5, park1: 1.2, ring: 1.6, sun: 1.6, art: 3.0, board: 6.2, stars: 2.6, const: 1.6, party: 5, quote: 6, close1: 1.3, close2: 2.6 };
const span = k => D[k] + PAD[k]; fs.writeFileSync('span.json', JSON.stringify(Object.fromEntries(Object.keys(D).map(k => [k, span(k)]))));
const VCLOCK = () => { let now = performance.now(); const q = new Map(); let id = 1; performance.now = () => now; window.requestAnimationFrame = f => { q.set(id, f); return id++; }; window.cancelAnimationFrame = i => q.delete(i);
  window.__tick = ms => { now += ms; const run = [...q.values()]; q.clear(); run.forEach(f => { try { f(now); } catch (e) { console.error(e); } }); }; };
const FPS = 12, lerp = (a, b, t) => a + (b - a) * t, ease = t => t * t * (3 - 2 * t);
async function open(url, css, settle) { const b = await chromium.launch({ args: ['--use-gl=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }); const p = await b.newPage({ viewport: { width: 1280, height: 720 } }); const errs = []; p.on('pageerror', e => { errs.push(String(e)); console.log('PAGEERR', String(e).slice(0, 200)); }); await p.addInitScript(VCLOCK);
  await p.goto(url, { timeout: 300000 }); await p.waitForTimeout(settle || 9000); if (css) await p.addStyleTag({ content: css });
  const tick = async (n, ms) => { for (let i = 0; i < n; i++) await p.evaluate(ms => window.__tick(ms), ms || 1000 / FPS / 2); };
  const clip = async (name, secs, each) => { const dir = 'fr/' + name; fs.mkdirSync(dir, { recursive: true }); const n = Math.round(secs * FPS); for (let i = 0; i < n; i++) { if (each) await each(i / Math.max(1, n - 1), i, n); await tick(2); await p.screenshot({ path: dir + '/' + String(i).padStart(5, '0') + '.jpg', type: 'jpeg', quality: 91 }); } console.log(name, n, 'frames'); };
  return { b, p, tick, clip, errs }; }
const SITES = {
  async blake() { const { b, p, tick, clip } = await open('http://localhost:8767/blake/index.html#stream', '.mast,.top-actions,.rail,.hint,#hint{display:none !important}', 16000);
    const go = async id => { await p.evaluate(id => { visit(STOPS.findIndex(s => s.id === id), { instant: true, fromHash: true }); }, id); await tick(8, 60); await p.evaluate(() => document.getElementById('labelClose').click()); await tick(30, 50); };
    const look = (x, z, yaw, pitch) => p.evaluate(a => gallery.lookFrom(a[0], a[1], a[2], a[3]), [x, z, yaw, pitch]), btn = k => p.evaluate(k => { const q = document.querySelectorAll('.try button')[k]; if (q) q.click(); }, k);
    await go('stream'); await look(15.5, 30, 1.88, 0.1); await tick(40, 50);
    await clip('open1', span('open1'), t => look(lerp(15.5, 9.4, ease(t)), lerp(30, 33.3, ease(t)), lerp(1.88, Math.PI / 2 + 0.05, ease(t)), 0.12));
    await go('edge'); await clip('open2', span('open2'), (t, i, n) => i === Math.round(n * 0.45) ? btn(0) : null);
    await go('stream'); await look(9.4, 33.5, Math.PI / 2, 0.1); await tick(30, 50);
    await clip('gate', span('gate'), t => look(lerp(9.4, 5.25, ease(t)), 33.5, Math.PI / 2, lerp(0.12, 0.05, t)));
    await go('ci_tent'); await clip('tent', span('tent'), t => look(lerp(9.3, 8.2, t), 120, Math.PI / 2 + lerp(-0.45, 0.45, ease(t)), 0.13));
    await go('ci_hybrid'); await clip('hybrid', span('hybrid'), t => { const d = lerp(1.75, 10, ease(Math.min(1, t * 1.25))); return look(9.284 - 0.7071 * d, 113.756 + 0.7071 * d, -Math.PI / 4, lerp(0.1, 0.02, t)); });
    await go('ci_checker'); await clip('checker', span('checker'), (t, i, n) => i === Math.round(n * 0.38) ? btn(0) : i === Math.round(n * 0.7) ? btn(0).then(() => btn(1)) : null);
    await go('ci_peep'); await p.evaluate(() => { gallery.circ.ames.auto = true; gallery.circ.ames.a = 0.22; }); await clip('ames', span('ames'), t => t < 0.62 ? look(2.5, 124.2, Math.PI, 0) : look(lerp(2.5, 4.5, ease((t - 0.62) / 0.38)), lerp(124.2, 123.2, ease((t - 0.62) / 0.38)), Math.PI + lerp(0, 0.32, ease((t - 0.62) / 0.38)), 0.02));
    await go('ci_kinetic'); await clip('drum', span('drum'));
    await go('ci_hall'); await look(1.2, 200.35, Math.PI / 2 + 0.1, -0.03); await tick(40, 50);
    await clip('hall', span('hall'), (t, i, n) => { if (i === Math.round(n * 0.3)) p.evaluate(() => { gallery.circ.light.i = 4; }); const z = t < 0.3 ? lerp(0.35, -0.6, t / 0.3) : -0.6 + 1.5 * Math.sin((t - 0.3) / 0.7 * Math.PI * 1.6); return look(1.2, 200 + z, Math.PI / 2 + 0.1, -0.03); });
    await p.evaluate(() => { gallery.circ.light.i = 3; }); await look(0.9, 200.25, Math.PI / 2 + 0.13, 0.02); await tick(30, 50);
    await clip('laser', span('laser'), (t, i) => i === 6 ? p.evaluate(() => { gallery.circ.laser.on = true; }) : null);
    await b.close(); },
  async jooles() { const { b, p, tick, clip } = await open('http://localhost:8767/jooles/index.html#darwin', '.mast,.top,.rail,.hint,#hint,#strip,.luca-say{display:none !important}', 16000);
    const go = async id => { await p.evaluate(id => { JOOLES.visit(JOOLES.stops.findIndex(s => s.id === id), { instant: true }); }, id); await tick(8, 60); await p.evaluate(() => document.getElementById('labelClose').click()); await tick(30, 50); };
    const look = (x, z, yaw, pitch) => p.evaluate(a => JOOLES.gallery().lookFrom(a[0], a[1], a[2], a[3]), [x, z, yaw, pitch]);
    await go('darwin'); await clip('evo1', span('evo1'), t => t < 0.45 ? null : look(13.4, 15.2, Math.PI + lerp(0.75, -0.75, ease((t - 0.45) / 0.55)), 0.03));
    const each = span('evo2') / 4; for (const id of ['drift', 'landscape', 'price', 'web']) { await go(id); await clip('evo2_' + id, each); }
    const e3 = span('evo3') / 3; for (const id of ['margulis', 'niche', 'baldwin']) { await go(id); await clip('evo3_' + id, e3); }
    await b.close(); },
  async park() { const { b, p, tick, clip } = await open('http://localhost:8767/park/index.html?scale=1&bounces=8&aa=4&caus=1024&torU=128&torV=384&cube=1024&t=' + Date.UTC(2026, 5, 21, 13, 0), '.mast,.top,#strip,#label,#caption,#about{display:none !important}', 14000);
    const ev = (f, a) => p.evaluate(f, a), look = (x, z, yaw, pitch) => ev(a => PARK.P.lookFrom(a[0], a[1], a[2], a[3], 55), [x, z, yaw, pitch]), settle = () => tick(24, 40);
    await ev(() => { window.P = PARK.P; P.state.rate = 1; }); await look(0, -104, Math.PI, 0.08); await settle();
    await clip('park1', span('park1'), t => look(0, lerp(-104, -86, ease(t)), Math.PI, 0.09));
    await clip('ring', span('ring'), t => { const a = lerp(-0.5, 0.75, ease(t)), r = lerp(46, 38, t); return look(r * Math.sin(a), -r * Math.cos(a), Math.PI - a, 0.2); });
    await ev(() => { P.setTime(Date.UTC(2026, 5, 21, 14, 20)); }); await look(19, -15, Math.PI - 0.9, -0.4); await settle(); await ev(() => { P.state.rate = 900; });
    await clip('sun', span('sun')); await ev(() => { P.state.rate = 1; P.setTime(Date.UTC(2026, 5, 21, 13, 30)); });
    for (const k of ['art:morning_stars', 'art:sun_gate']) { const pose = await ev(k => PARK.places.find(q => q.id === k).pose, k); await look(pose[0], pose[1], pose[2], pose[3]); await settle(); const f = [-Math.sin(pose[2]), -Math.cos(pose[2])]; await clip('art_' + k.slice(4), span('art') / 2, t => look(pose[0] + f[0] * 2.2 * t, pose[1] + f[1] * 2.2 * t, pose[2], pose[3])); }
    await ev(() => { P.setTime(Date.UTC(2026, 10, 13, 14, 45)); }); await look(24, -54, 2.214, 0.13); await settle();
    await clip('board', span('board'), (t, i, n) => i === Math.round(n * 0.22) ? ev(sec => P.runTo(Date.UTC(2026, 10, 13, 18, 50), sec), span('board') * 0.7) : null);
    await ev(() => { P.setTime(Date.UTC(2026, 10, 13, 21, 30)); }); await look(0, -62, Math.PI, 0.55); await settle(); await ev(() => { P.state.rate = 420; });
    await clip('stars', span('stars'));
    await ev(() => { P.state.lines = true; P.state.names = true; P.dirtyCubes(); P.state.rate = 1300; }); await look(0, -30, 0, 0.8); await settle();
    await clip('const_a', span('const') / 2);
    await ev(() => { P.setSite('equator'); P.setTime(Date.UTC(2026, 10, 13, 22, 0)); }); await look(0, -30, Math.PI, 0.7); await settle(); await ev(() => { P.state.rate = 1300; });
    await clip('const_b', span('const') / 2);
    await ev(() => { P.setSite('felpham'); P.state.lines = false; P.state.names = false; P.dirtyCubes(); P.setTime(Date.UTC(2026, 10, 13, 22, 30)); P.state.rate = 1; }); await look(0, -78, Math.PI, 0.36); await settle();
    await ev(() => { PARK.show.start(); }); await tick(12 * 6, 1000 / 12);
    await clip('partylong', 52);
    await clip('under', 7.5, t => look(2.5, lerp(-9, -5, t), Math.PI, 1.02));
    await clip('wide', 9, t => look(lerp(-34, -26, t), -74, Math.PI + 0.33, 0.3));
    console.log('show', JSON.stringify(await ev(() => PARK.show.state()))); await b.close(); }
};
SITES[site]().then(() => console.log(site, 'done')).catch(e => { console.error('FAILED', e); process.exit(1); });
