/* Bets on the model, written before the run. Each line says what would count as a pass.
   Run: node test_jellyfish.js > test_out.txt   (the output is kept whether it passes or not) */
const JM = require('./model.js');
const out = []; let fails = 0;
function bet(name, value, lo, hi, note) { const ok = value >= lo && value <= hi; if (!ok) fails++; out.push((ok ? 'PASS' : 'FAIL') + '  ' + name + ': ' + (+value.toPrecision(4)) + '  (bet: ' + lo + ' to ' + hi + ')' + (note ? '  [' + note + ']' : '')); }
function run(J, secs, W, each) { const n = Math.round(secs * 60); for (let i = 0; i < n; i++) { J.step(1 / 60, W || 1); if (each) each(i); } }

/* 1 the ring formula: on the axis of one ring the speed is Gamma / 2R */
{ const J = JM.make({ seed: 1 }), o = [0, 0, 0]; J.S.rings.length = 0; J.S.rings.push({ x: 0, y: 0, z: 0, nx: 0, ny: 1, nz: 0, R: 0.03, G: 1e-3, c: 1e-5, stop: false }); J.ringVel(0, 0, 0, o); bet('ring speed at its centre, as a ratio to Gamma/2R', o[1] / (1e-3 / 0.06), 0.99, 1.01); 
  J.ringVel(0, 0.04, 0, o); bet('ring speed on the axis at z = 0.04 m, ratio to Gamma R^2 / 2(R^2+z^2)^1.5', o[1] / (1e-3 * 9e-4 / (2 * Math.pow(9e-4 + 16e-4, 1.5))), 0.99, 1.01); }
/* 2 swimming, warm surface water at night */
{ const J = JM.make({ seed: 2, hour: 23, depth: 12 }), S = J.S; let v = 0, n = 0, coast = 0, fr = 0, c0 = 0; run(J, 20); run(J, 120, 1, () => { v += S.speed; n++; if (S.cyc.n !== c0) { c0 = S.cyc.n; coast += S.cyc.coastShare; fr += S.cyc.froude; } });
  const cy = S.cyc.n; bet('mean speed, cm/s, 7.2 cm bell at ' + S.T.toFixed(1) + ' C', v / n * 100, 1.5, 5, 'Arai 1997: 3.3 for migrating Pelagia');
  bet('Reynolds number', S.Re, 300, 5000);
  bet('share of the stride made after the muscle is off and the bell is reopening', coast / Math.max(1, cy - 0) * (cy / Math.max(1, cy)), 0.2, 0.6, 'Gemmell 2013: 0.32 in the pause proper');
  bet('Froude efficiency', fr / Math.max(1, cy), 0.09, 0.6, 'earlier estimates 0.09 to 0.53'); }
/* 3 pulse rate at 18 C */
{ const J = JM.make({ seed: 3, hour: 23, depth: 12 }); J.set.dT = -6; const S = J.S; run(J, 20); const p0 = S.pulses, t0 = S.tm; run(J, 120); bet('pulses per second at ' + S.T.toFixed(1) + ' C', (S.pulses - p0) / (S.tm - t0), 0.85, 1.35, 'about 1.1 at 18 C'); }
/* 4 the day's journey */
{ const J = JM.make({ seed: 4, hour: 20.6, depth: 11 }), S = J.S; let zd = 0, nd = 0, zn = 0, nn = 0; run(J, 36 * 3600 / 600 * 1.0 + 3600 * 24 / 600, 600, () => { if (S.day >= 1) { if (S.hour > 11 && S.hour < 15) { zd += -S.p[1]; nd++; } if (S.hour > 23 || S.hour < 3) { zn += -S.p[1]; nn++; } } });
  bet('mean depth 11:00 to 15:00, m', zd / Math.max(1, nd), 250, 520, 'reported 300 to 500 by day'); bet('mean depth 23:00 to 03:00, m', zn / Math.max(1, nn), 2, 60, 'reported near the surface, peak about 12 m'); }
/* 5 fed and starved */
{ const J = JM.make({ seed: 5, hour: 20.6, depth: 11 }), S = J.S; run(J, 5 * 86400 / 600, 600); bet('fed: reserve after five days, % of a well-fed animal', S.Rv / (0.2 * J.carbonOf(S.D)) * 100, 60, 170); bet('fed: health after five days', S.health, 0.9, 1);
  const K = JM.make({ seed: 5, hour: 20.6, depth: 11 }), T = K.S; K.set.prey = 0; const C0 = T.Cs + T.Rv, D0 = T.D; run(K, 20 * 86400 / 600, 600); bet('starved: carbon lost per day, %', (1 - Math.pow((T.Cs + T.Rv) / C0, 1 / 20)) * 100, 1, 8, 'Lilley 2014: 6.6 to 7.1 % of mass a day'); bet('starved: bell after twenty days, as a share of its first diameter', T.D / D0, 0.5, 0.97); }
/* 6 light only at night, and it tires */
{ const J = JM.make({ seed: 6, hour: 13, depth: 5 }); run(J, 5); bet('glow from a firm touch at 13:00', J.touch(0, 0.5, 1), 0, 0.02, 'no response by day');
  const K = JM.make({ seed: 6, hour: 0.5, depth: 12 }); run(K, 5); const a = K.touch(0, 0.5, 1); let b = a; for (let i = 0; i < 4; i++) b = K.touch(0, 0.5, 1); bet('glow from a firm touch at 00:30', a, 0.5, 1); bet('fifth touch as a share of the first', b / a, 0, 0.5, 'the store tires'); }
/* 7 steering comes out of the uneven beat */
{ const J = JM.make({ seed: 7, hour: 23, depth: 20 }), S = J.S; run(J, 10); const a0 = S.a.slice(), want = [a0[2], 0, -a0[0]]; const n = Math.hypot(want[0], want[2]); want[0] /= n; want[2] /= n; let t = -1;
  for (let i = 0; i < 60 * 60; i++) { J.step(1 / 60, 1); S.drive[0] = want[0]; S.drive[1] = 0; S.drive[2] = want[2]; const d = S.a[0] * want[0] + S.a[2] * want[2]; if (t < 0 && d > Math.cos(30 * Math.PI / 180)) { t = i / 60; break; } }
  bet('seconds to swing within 30 degrees of a heading a quarter turn away', t < 0 ? 999 : t, 1, 30); }
out.push(fails ? fails + ' bet(s) failed' : 'all bets held'); console.log(out.join('\n')); process.exitCode = fails ? 1 : 0;
