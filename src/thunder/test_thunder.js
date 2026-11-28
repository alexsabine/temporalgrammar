// Runs every bet in BETS.md. Usage: node test_thunder.js > test_output_vN.txt
const T = require('./model.js');
const SEEDS = [11, 22, 33, 44, 55];
const RUN = 3600;
const f = (x, d = 3) => (x == null || !isFinite(x)) ? String(x) : x.toFixed(d);
const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
const median = a => { const b = [...a].sort((x, y) => x - y); const n = b.length; return n % 2 ? b[(n - 1) / 2] : (b[n / 2 - 1] + b[n / 2]) / 2; };
const out = [];
const log = s => { out.push(s); console.log(s); };
const results = {};

const runs = {};
const storm = (seed, opts) => T.makeStorm(seed, opts).run(RUN);
for (const s of SEEDS) runs[s] = storm(s);

// B1
{
  log('\nB1  flashes start between E_rb and 1.35 E_rb. Pass: >= 99% of flashes, default storm, five seeds');
  let n = 0, ok = 0;
  for (const s of SEEDS) {
    const S = runs[s]; const fl = S.flashes;
    const r = fl.map(x => x.E / S.Erb);
    const inb = r.filter(x => x >= 1 && x <= 1.35).length;
    n += fl.length; ok += inb;
    log(`  seed ${s}: flashes ${fl.length}, E/E_rb min ${f(Math.min(...r))} median ${f(median(r))} max ${f(Math.max(...r))}, in band ${inb}`);
  }
  log(`  E_rb = ${f(runs[11].Erb / 1000, 1)} kV/m; share in band ${f(ok / n, 4)}  B1 ${ok / n >= 0.99 ? 'PASS' : 'FAIL'}`);
  results.B1 = ok / n >= 0.99;
}

// B2
{
  log('\nB2  flash rate rises with updraft. Pass: mean rate rises at every step; default 2 to 12 per minute');
  const ws = [6, 8, 10, 12, 14], rates = [];
  for (const w of ws) {
    const r = SEEDS.map(s => (w === 10 ? runs[s] : storm(s, { wbar: w })).flashes.length / (RUN / 60));
    rates.push(mean(r));
    log(`  wbar ${w}: per seed ${r.map(x => f(x, 2)).join(' ')}  mean ${f(mean(r), 2)} per minute`);
  }
  let mono = true; for (let i = 1; i < rates.length; i++) if (!(rates[i] > rates[i - 1])) mono = false;
  const lx = ws.map(Math.log), ly = rates.map(Math.log), mx = mean(lx), my = mean(ly);
  let sxy = 0, sxx = 0; for (let i = 0; i < ws.length; i++) { sxy += (lx[i] - mx) * (ly[i] - my); sxx += (lx[i] - mx) ** 2; }
  const pass = mono && rates[2] >= 2 && rates[2] <= 12;
  log(`  monotone ${mono}; exponent of rate on wbar ${f(sxy / sxx, 2)} (Price & Rind 1992: about 4.5 across storms; guess here 2 to 3)  B2 ${pass ? 'PASS' : 'FAIL'}`);
  results.B2 = pass;
}

// B3
let leaders = [];
{
  log('\nB3  leader is a fractal. (a) eta=1 radial, 1,200 cells, 3 seeds: mean D in 1.60 to 1.85. (b) page settings, 20 channels: mean D in 1.10 to 1.60');
  const da = [1, 2, 3].map(s => T.boxDimension(T.growRadial(s, { eta: 1, cells: 1200 })));
  const pa = mean(da) >= 1.6 && mean(da) <= 1.85;
  log(`  (a) D ${da.map(x => f(x)).join(' ')}  mean ${f(mean(da))}  ${pa ? 'pass' : 'FAIL'}`);
  const t0 = Date.now();
  for (let s = 1; s <= 20; s++) leaders.push(T.growLeader(100 + s));
  const ms = (Date.now() - t0) / 20;
  const db = leaders.map(L => T.boxDimension(L.nodes.map(n => [n.x, n.y])));
  const pb = mean(db) >= 1.1 && mean(db) <= 1.6;
  log(`  (b) D ${db.map(x => f(x, 2)).join(' ')}  mean ${f(mean(db))}  ${pb ? 'pass' : 'FAIL'}; cells per channel mean ${f(mean(leaders.map(L => L.nodes.length)), 0)}, ${f(ms, 0)} ms per channel`);
  log(`  B3 ${pa && pb ? 'PASS' : 'FAIL'}`);
  results.B3 = pa && pb;
}

// B4
{
  log('\nB4  leader downward speed over 20 channels. Pass: mean in 1e5 to 3e5 m/s');
  const v = leaders.map(L => { const c = L.nodes[L.contact]; const drop = (L.H - 1) * T.CELL; return drop / (c.depth * T.STEP_TIME); });
  const pass = mean(v) >= 1e5 && mean(v) <= 3e5;
  log(`  per channel (1e5 m/s): ${v.map(x => f(x / 1e5, 2)).join(' ')}`);
  log(`  mean ${f(mean(v) / 1e5, 2)} x 1e5 m/s; time to ground mean ${f(mean(leaders.map(L => L.nodes[L.contact].depth * T.STEP_TIME * 1000)), 1)} ms  B4 ${pass ? 'PASS' : 'FAIL'}`);
  results.B4 = pass;
}

// B5
{
  log('\nB5  strokes (consistency), 2,000 flashes to ground. Pass: mean strokes 3.0 to 3.7, GM interstroke 50 to 70 ms');
  const S = T.makeStorm(7);
  const counts = [], gaps = [];
  for (let i = 0; i < 2000; i++) { const st = S.strokes(); counts.push(st.length); for (let j = 1; j < st.length; j++) gaps.push(st[j] - st[j - 1]); }
  const gm = Math.exp(mean(gaps.map(Math.log)));
  const pass = mean(counts) >= 3 && mean(counts) <= 3.7 && gm >= 0.05 && gm <= 0.07;
  log(`  mean strokes ${f(mean(counts))}, single-stroke share ${f(counts.filter(c => c === 1).length / 2000)}, GM interval ${f(gm * 1000, 1)} ms  B5 ${pass ? 'PASS' : 'FAIL'}`);
  results.B5 = pass;
}

// B6
{
  log('\nB6  thunder timing (consistency), 20 channels at 9 km. Pass: onset and duration within 2 ms; onset 25.0 to 28.5 s');
  const c = T.soundSpeed(15), D = 9000, L = [0, 2, 0];
  let ok = true; const ons = [];
  for (const Ld of leaders) {
    const segs = [];
    for (const n of Ld.nodes) if (n.parent >= 0) {
      const p = Ld.nodes[n.parent];
      const P3 = q => [(q.x - Ld.W / 2) * T.CELL, (Ld.H - 1 - q.y) * T.CELL, D];
      segs.push([P3(p), P3(n)]);
    }
    const th = T.thunderArrivals(segs, L, c);
    const tmin = Math.min(...th.arr.map(a => a.t)), tmax = Math.max(...th.arr.map(a => a.t));
    if (Math.abs(tmin - th.onset) > 0.002 || Math.abs(tmax - tmin - th.duration) > 0.002 || th.onset < 25 || th.onset > 28.5) ok = false;
    ons.push([th.onset, th.duration]);
  }
  log(`  c = ${f(c, 1)} m/s; onset s ${ons.slice(0, 6).map(o => f(o[0], 2)).join(' ')} ...; rumble s ${ons.slice(0, 6).map(o => f(o[1], 2)).join(' ')} ...  B6 ${ok ? 'PASS' : 'FAIL'}`);
  results.B6 = ok;
}

// C1
{
  log('\nC1  S_n = 2 B_n / sigma on every occasion (R3). Pass: |S - 2B/sigma| < 1e-9 max(1,S)');
  let ok = true, n = 0, worst = 0;
  for (const s of SEEDS) for (const o of runs[s].occasions) {
    n++; const e = Math.abs(o.S - 2 * o.B / T.DEFAULTS.sigma); worst = Math.max(worst, e / Math.max(1, o.S)); if (e > 1e-9 * Math.max(1, o.S)) ok = false;
  }
  log(`  occasions ${n}, worst relative error ${worst.toExponential(2)}  C1 ${ok ? 'PASS' : 'FAIL'}`);
  results.C1 = ok;
}

// C2
{
  log('\nC2  surplus needs a fluctuating force (Errata 1). Pass: nu=0 gives S < 1e-12 on every occasion. nu=2.5 reported');
  let ok = true, n0 = 0, maxS0 = 0;
  for (const s of SEEDS) { const S = storm(s, { nu: 0 }); for (const o of S.occasions) { n0++; maxS0 = Math.max(maxS0, o.S); if (o.S >= 1e-12) ok = false; }
    const T_ = S.occasions.map(o => o.T); log(`  nu=0 seed ${s}: occasions ${S.occasions.length}, max S ${maxS0.toExponential(2)}, interval mean ${f(mean(T_), 2)} s, CV ${f(Math.sqrt(mean(T_.map(x => (x - mean(T_)) ** 2))) / mean(T_))}`); }
  for (const s of SEEDS) {
    const oc = runs[s].occasions, pos = oc.filter(o => o.S > 1e-9);
    const T_ = oc.map(o => o.T), m = mean(T_);
    log(`  nu=2.5 seed ${s}: occasions ${oc.length}, S>0 in ${f(pos.length / oc.length)} , mean S ${f(mean(oc.map(o => o.S)), 4)}, max S ${f(Math.max(...oc.map(o => o.S)), 3)}, interval CV ${f(Math.sqrt(mean(T_.map(x => (x - m) ** 2))) / m)}`);
  }
  log(`  C2 ${ok ? 'PASS' : 'FAIL'} (guess: S>0 in under 20% of occasions with turbulence)`);
  results.C2 = ok;
}

// C3
{
  log('\nC3  the cut at the opposite state. Pass: median half-turn fraction at the flash >= 0.95, default storm');
  const meds = SEEDS.map(s => median(runs[s].occasions.map(o => o.half)));
  log(`  default: per seed median ${meds.map(x => f(x)).join(' ')}; share of occasions >= 0.95: ${f(mean(SEEDS.map(s => runs[s].occasions.filter(o => o.half >= 0.95).length / runs[s].occasions.length)))}`);
  for (const w of [6, 8, 12, 14]) {
    const m = SEEDS.map(s => median(storm(s, { wbar: w }).occasions.map(o => o.half)));
    log(`  wbar ${w}: median half-turn ${f(mean(m))}`);
  }
  const pass = median(meds) >= 0.95;
  log(`  C3 ${pass ? 'PASS (grade REDUCES: the hazard model gives the same)' : 'FAIL'}`);
  results.C3 = pass;
}

// C4
{
  log('\nC4  salience in regeneration. Pass: salience MSE <= 0.95 x no-salience MSE in >= 4 of 5 seeds');
  const q = 0.5, sig = T.DEFAULTS.sigma;
  let wins = 0;
  for (const s of SEEDS) {
    const oc = runs[s].occasions; const e = { sal: [], A: [], B: [], C: [] };
    for (let n = 5; n < oc.length - 1; n++) {
      let ws = 0, wv = 0, as = 0, av = 0;
      for (let j = 0; j <= n; j++) {
        const age = Math.pow(q, n - j), sal = Math.exp(oc[j].S * sig / Math.PI);
        ws += age * sal; wv += age * sal * oc[j].T; as += age; av += age * oc[j].T;
      }
      const y = oc[n + 1].T;
      e.sal.push((wv / ws - y) ** 2); e.A.push((av / as - y) ** 2); e.B.push((oc[n].T - y) ** 2);
      e.C.push((mean(oc.slice(0, n + 1).map(o => o.T)) - y) ** 2);
    }
    const r = mean(e.sal) / mean(e.A); if (r <= 0.95) wins++;
    log(`  seed ${s}: MSE s^2  salience ${f(mean(e.sal), 2)}  A no salience ${f(mean(e.A), 2)}  B last ${f(mean(e.B), 2)}  C all-past mean ${f(mean(e.C), 2)}  ratio sal/A ${f(r, 4)}`);
  }
  log(`  wins ${wins}/5  C4 ${wins >= 4 ? 'PASS' : 'FAIL'}`);
  results.C4 = wins >= 4;
}

// C5
{
  log('\nC5  thermodynamic-length bound Q T >= (sigma C)^2 (R6, zeta=1). Pass: every occasion');
  let ok = true, n = 0, minSlack = Infinity; const sig = T.DEFAULTS.sigma;
  for (const s of SEEDS) for (const o of runs[s].occasions) {
    n++; const lhs = o.diss * o.T, rhs = (sig * o.C) ** 2; const sl = (lhs - rhs) / Math.max(rhs, 1e-300);
    minSlack = Math.min(minSlack, sl); if (sl < -1e-9) ok = false;
  }
  log(`  occasions ${n}, smallest relative slack ${f(minSlack, 4)}  C5 ${ok ? 'PASS' : 'FAIL'}`);
  results.C5 = ok;
}

log('\nSummary: ' + Object.entries(results).map(([k, v]) => `${k} ${v ? 'PASS' : 'FAIL'}`).join(', '));
