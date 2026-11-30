const M = require('./model.js'); const PI = Math.PI;
const out = []; const say = (ok, name, detail) => { const l = (ok ? 'PASS  ' : 'FAIL  ') + name + '  ' + detail; out.push(l); console.log(l); };
const tr = M.buildTrack(); console.log('track', tr.length.toFixed(0), 'm;', 'stations start at', Array.from(tr.s0).map(v => v.toFixed(0)).join(' '));
function run(opts, hook) { const r = M.newRide(tr, opts); r.go(); const log = { cuts: [], gmin: 9, gmax: -9, glat: 0, hrBad: 0, hrPre: [9e9, 0], E: [], stall: 0, vtop: 9e9, stT: [] }; let n = 0, lastSt = 0, t0 = 0;
  while (!r.done && n++ < 2e5) { if (hook) hook(r); r.step(1 / 60); const m = tr.meta[Math.min(tr.N - 1, Math.floor(r.s / tr.DS))];
    for (const e of r.events.splice(0)) if (e.type === 'cut') { log.cuts.push(Object.assign({ t: r.t }, e)); log.stT.push(r.t - t0); t0 = r.t; }
    if (r.t > 1) { log.gmin = Math.min(log.gmin, r.g); log.gmax = Math.max(log.gmax, r.g); log.glat = Math.max(log.glat, Math.abs(r.glat)); }
    if (r.hr > M.maxHR(r.age) + .01) log.hrBad++; if (r.age < 0 && r.hr > 0 && r.st === 2 && r.u > .5) { log.hrPre[0] = Math.min(log.hrPre[0], r.hr); log.hrPre[1] = Math.max(log.hrPre[1], r.hr); }
    if (r.st === 1 && r.hr > 0) log.hrSource = true;
    if (m.mode === 'free') { const f = M.frame(tr, r.s); log.E.push([r.st, r.v * r.v + 2 * M.G * f.p[1], r.s]); if (r.v < .2) log.stall++; if (m.loop && Math.abs(Math.cos(m.pit) + 1) < .02) log.vtop = Math.min(log.vtop, r.v); } }
  log.T = r.t; log.r = r; return log; }
const a = run({});
/* 1 */ { let worst = 0, st = -1, e0 = 0, ep = 0; for (const [s, e] of a.E) { if (s !== st) { st = s; e0 = e; ep = e; } worst = Math.max(worst, (e - ep) / e0); ep = e; } say(worst < .005, '1a energy never rises on free stretches', 'worst rise ' + (worst * 100).toFixed(4) + '%');
  const b = run({ drag: 0 }); const e7 = b.E.filter(x => x[0] === 7); /* friction term remains; measure it */ const top = e7[0][1], foot = e7[Math.min(e7.length - 1, 220)][1];
  const c = M.newRide(tr, { drag: 0 }); c.go(); let guard = 0; while (c.st < 7 && guard++ < 2e5) c.step(1 / 60); const s0 = c.s, f0 = M.frame(tr, c.s), E0 = c.v * c.v + 2 * M.G * f0.p[1]; let lost = 0; while (c.s < s0 + 80) { c.step(1 / 60); } const f1 = M.frame(tr, c.s), E1 = c.v * c.v + 2 * M.G * f1.p[1]; const fr = 2 * .012 * M.G * (c.s - s0);
  say(Math.abs(E0 - E1 - fr) / E0 < .005, '1b energy conserved without drag (rolling friction accounted)', 'E0 ' + E0.toFixed(1) + ' E1 ' + E1.toFixed(1) + ' friction ' + fr.toFixed(1)); }
/* 2 */ { let rad = 0; for (let i = 0; i < tr.N; i++) { const m = tr.meta[i]; if (m.loop && Math.abs(Math.cos(m.pit) + 1) < .02) { const kp = 2 * PI * (1 - Math.cos(2 * PI * .5)) / 128; rad = 1 / kp; } }
  say(a.stall === 0 && a.vtop >= Math.sqrt(M.G * rad), '2 loop completed', 'stalled samples ' + a.stall + ', speed over the top ' + a.vtop.toFixed(1) + ' m/s, needed ' + Math.sqrt(M.G * rad).toFixed(1) + ' (radius there ' + rad.toFixed(1) + ' m)'); }
/* 3 */ say(a.gmin > -1.5 && a.gmax < 5.5 && a.glat < 1.8, '3 loads', 'seat ' + a.gmin.toFixed(2) + ' to ' + a.gmax.toFixed(2) + ' g, sideways up to ' + a.glat.toFixed(2) + ' g');
/* 4 */ { const worstC = Math.max.apply(null, a.cuts.map(c => Math.abs(c.C - PI))), worstS = Math.max.apply(null, a.cuts.map(c => c.S));
  say(worstC < .02 && worstS < .02, '4a count at the cut is pi with no going back', 'worst |C-pi| ' + worstC.toFixed(4) + ', worst S ' + worstS.toFixed(4));
}
/* 11 */ { let psi = 0; const b = run({}, r => { const on = r.st === 6 && r.holdT > 2 && !r.held && r.v < .02; r.input.gazeRate = on ? 1 : 0; if (on) psi += 1 / 60; });
  const S = b.cuts[6].S; say(psi > 3 && Math.abs(S - M.GAZE * psi) / (M.GAZE * psi) < .05, '11 looking while still', 'gaze travel ' + psi.toFixed(2) + ' rad, S ' + S.toFixed(3) + ', a tenth of it ' + (M.GAZE * psi).toFixed(3)); }
/* 12 */ { let sum = 0, prevS = null; const L = tr.s0[6] - tr.s0[5]; const b = run({}, r => { r.input.gazeRate = r.st === 5 ? .6 : 0; if (r.st === 5) { if (prevS !== null) sum += Math.hypot(PI * (r.s - prevS) / L, M.GAZE * .6 / 60); prevS = r.s; } });
  const S = b.cuts[5].S, ind = sum - PI; say(Math.abs(S - ind) / ind < .01 + .05 / ind * 0 && ind > .1, '12 path minus shortest path', 'model S ' + S.toFixed(4) + ', independent ' + ind.toFixed(4) + ' (includes the fork, under bet 14)'); }
/* 13 */ { const f = st => { let psi = 0; const b = run({}, r => { const on = r.st === st && psi < 6; r.input.gazeRate = on ? 1.5 : 0; if (on) psi += 1.5 / 60; }); return b.cuts[st].S; }; const slow = f(2), fast = f(7);
  say(slow / fast >= 3, '13 looking at speed adds less', 'womb S ' + slow.toFixed(3) + ', forge S ' + fast.toFixed(3) + ', ratio ' + (slow / fast).toFixed(1)); }
/* 14 */ { const b = run({}, r => { r.input.lean = 1; }); const worst = Math.max.apply(null, b.cuts.map(c => c.S)); say(worst < .05, '14 a fork alone adds little', 'largest S with every fork taken and no looking ' + worst.toFixed(4)); }
/* 5 */ say(a.cuts.length === 12 && a.cuts.every((c, i) => c.st === i), '5 twelve cuts in order', a.cuts.length + ' cuts');
/* 6 */ { const occ = a.r.occ.map((o, i) => Object.assign({}, o, { S: (i * 37 % 11) / 5 })); let ok = true, worst = 0; const q = .6, n = occ.length - 1, R = M.regenerate(occ, [.5, .5, .5], q);
  const raw = [Math.pow(q, n + 1)].concat(occ.map((o, j) => Math.pow(q, n - j) * Math.exp(o.S / PI))), Z = raw.reduce((x, y) => x + y, 0); raw.forEach((w, i) => worst = Math.max(worst, Math.abs(w / Z - R.w[i])));
  const sum = R.w.reduce((x, y) => x + y, 0), z0 = a.r.occ.map(o => Object.assign({}, o, { S: 0 })), lo = M.regenerate(z0, [0, 0, 0], .2).w, hi = M.regenerate(z0, [0, 0, 0], .95).w;
  say(Math.abs(sum - 1) < 1e-9 && worst < 1e-9 && lo[lo.length - 1] > .5 && hi[hi.length - 1] < .2, '6 weights', 'sum-1 ' + (sum - 1).toExponential(1) + ', worst diff ' + worst.toExponential(1) + ', newest share q=.2: ' + lo[lo.length - 1].toFixed(3) + ', q=.95: ' + hi[hi.length - 1].toFixed(3)); }
/* 7 */ say(a.hrBad === 0 && a.hrPre[0] >= 110 && a.hrPre[1] <= 180 && !a.hrSource && a.r.hr === 0, '7 heart', 'over ceiling ' + a.hrBad + ' samples; before birth ' + a.hrPre[0].toFixed(0) + ' to ' + a.hrPre[1].toFixed(0) + '; in the Source ' + (a.hrSource ? 'beating' : 'silent') + '; at the end ' + a.r.hr.toFixed(0));
/* 8 */ say(a.T > 420 && a.T < 660, '8 length', (a.T / 60).toFixed(2) + ' min; by station (s): ' + a.stT.map(v => v.toFixed(0)).join(' '));
/* 9 */ { let worst = 9e9, at = ''; const cell = 8, grid = new Map(); const key = (x, y, z) => Math.floor(x / cell) + ',' + Math.floor(y / cell) + ',' + Math.floor(z / cell);
  for (let i = 0; i < tr.N; i += 2) { const k = key(tr.pos[i * 3], tr.pos[i * 3 + 1], tr.pos[i * 3 + 2]); if (!grid.has(k)) grid.set(k, []); grid.get(k).push(i); }
  for (let i = 0; i < tr.N; i += 2) { const x = tr.pos[i * 3], y = tr.pos[i * 3 + 1], z = tr.pos[i * 3 + 2]; for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) { const l = grid.get(key(x + dx * cell, y + dy * cell, z + dz * cell)); if (!l) continue;
      for (const j of l) { if (j - i < 80) continue; const d = Math.hypot(x - tr.pos[j * 3], y - tr.pos[j * 3 + 1], z - tr.pos[j * 3 + 2]); if (d < worst) { worst = d; at = 'station ' + tr.st[i] + ' at ' + (i * .5).toFixed(0) + ' m and station ' + tr.st[j] + ' at ' + (j * .5).toFixed(0) + ' m'; } } } }
  say(worst >= 5, '9 track clear of itself', 'nearest approach ' + worst.toFixed(1) + ' m (' + at + ')'); }
/* 10 */ { const b = run({}); say(a.cuts.every((c, i) => c.t === b.cuts[i].t), '10 same every time', 'cut times identical: ' + a.cuts.every((c, i) => c.t === b.cuts[i].t)); }
let ymin = 9e9, ymax = -9e9; for (let i = 0; i < tr.N; i++) { ymin = Math.min(ymin, tr.pos[i * 3 + 1]); ymax = Math.max(ymax, tr.pos[i * 3 + 1]); } console.log('height range', ymin.toFixed(1), ymax.toFixed(1), 'top speed', Math.max.apply(null, Array.from(tr.vd)).toFixed(1), 'm/s');
require('fs').writeFileSync(__dirname + '/' + (process.argv[2] || 'test_output.txt'), out.join('\n') + '\n');
