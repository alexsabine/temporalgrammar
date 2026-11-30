/* ───────────────────────── sound. Everything is made here; nothing is recorded. The heart is the clock. ───────────────────────── */
const AUDIO = (function () {
  let ac = null, master, comp, body, dry, rev, revG, noiseB, pads = [], padG, choir = [], choirG, windG, windF, rumbleG, sqG, breathG, breathF, humO, humG, humF = [];
  let lastBeat = -1, lastSt = -1, liftS = 0, openT = -1, started = false, stp = 0, humNote = 0;
  const mtof = m => 440 * Math.pow(2, (m - 69) / 12), hash = n => { let x = Math.imul(n | 0, 374761393) ^ 668265263; x = Math.imul(x ^ (x >>> 13), 1274126177); return ((x ^ (x >>> 16)) >>> 0) / 4294967296; };
  /* per station: chord for the pad (midi), how loud pad and voices are, where the body's filter sits, the tune's scale and how often it sounds */
  const SND = [
    { ch: [50, 57, 66, 76], pad: .10, choir: .03, lp: 9000, sc: [0, 2, 4, 7, 9, 12, 14], pl: .5, root: 62, rv: .5 },
    { ch: [26, 38, 38.08, 45], pad: .05, choir: 0, lp: 520, sc: [0], pl: 0, root: 50, rv: .7 },
    { ch: [38, 45, 50, 54], pad: .12, choir: .0, lp: 480, sc: [0, 2, 4, 7, 9, 12], pl: .0, root: 62, rv: .6, hum: .16 },
    { ch: [38, 39, 45, 51], pad: .12, choir: 0, lp: 480, sc: [0, 1, 5, 7], pl: 0, root: 50, rv: .5, hum: .05 },
    { ch: [43, 50, 59, 66], pad: .11, choir: .09, lp: 16000, sc: [0, 2, 4, 7, 9, 12, 14, 16], pl: .55, root: 67, rv: .6 },
    { ch: [48, 55, 64, 69], pad: .07, choir: .02, lp: 16000, sc: [0, 2, 4, 7, 9, 12, 14, 16, 19], pl: .95, pl2: .6, root: 72, rv: .3, bass: 2 },
    { ch: [45, 52, 57, 60], pad: .09, choir: 0, lp: 16000, sc: [0, 3, 7, 12], pl: 1, root: 69, rv: .25, tick: 1, mech: 1 },
    { ch: [38, 45, 50, 53], pad: .10, choir: .05, lp: 16000, sc: [0, 3, 5, 7, 10, 12, 15], pl: .8, pl2: .7, root: 62, rv: .3, kick: 1, hat: 1, bass: 1 },
    { ch: [41, 48, 57, 64], pad: .11, choir: .08, lp: 16000, sc: [0, 2, 4, 7, 9, 11, 12, 16], pl: .7, pl2: .35, root: 65, rv: .5, bass: 4 },
    { ch: [34, 41, 50, 57], pad: .12, choir: .07, lp: 16000, sc: [0, 2, 4, 7, 9, 12], pl: .5, root: 58, rv: .5, bass: 4 },
    { ch: [38, 45, 54, 59], pad: .11, choir: .08, lp: 9000, sc: [0, 2, 4, 7, 9, 12, 14], pl: .4, root: 62, rv: .65 },
    { ch: [38, 45, 50, 57], pad: .08, choir: .06, lp: 2600, sc: [0, 7, 12], pl: .25, root: 62, rv: .8 }
  ];
  function init() { ac = new (window.AudioContext || window.webkitAudioContext)(); const sr = ac.sampleRate;
    noiseB = ac.createBuffer(1, sr * 2, sr); { const d = noiseB.getChannelData(0), r = RIDE.rng(9); for (let i = 0; i < d.length; i++) d[i] = r() * 2 - 1; }
    master = ac.createGain(); master.gain.value = 0; comp = ac.createDynamicsCompressor(); comp.threshold.value = -16; comp.ratio.value = 4; comp.knee.value = 10; comp.connect(master); master.connect(ac.destination);
    body = ac.createBiquadFilter(); body.type = 'lowpass'; body.frequency.value = 9000; body.Q.value = .6; dry = ac.createGain(); dry.gain.value = .9; body.connect(dry); dry.connect(comp);
    rev = ac.createConvolver(); { const L = sr * 3.4 | 0, b = ac.createBuffer(2, L, sr), r = RIDE.rng(4); for (let c = 0; c < 2; c++) { const d = b.getChannelData(c); for (let i = 0; i < L; i++) d[i] = (r() * 2 - 1) * Math.pow(1 - i / L, 2.6); } rev.buffer = b; }
    revG = ac.createGain(); revG.gain.value = .4; body.connect(rev); rev.connect(revG); revG.connect(comp);
    padG = ac.createGain(); padG.gain.value = 0; const pf = ac.createBiquadFilter(); pf.type = 'lowpass'; pf.frequency.value = 1100; pf.Q.value = .4; padG.connect(pf); pf.connect(body);
    for (let i = 0; i < 4; i++) { const v = { o: [], g: ac.createGain() }; v.g.gain.value = .25; for (const det of [-7, 7]) { const o = ac.createOscillator(); o.type = 'sawtooth'; o.detune.value = det; o.frequency.value = 110; o.connect(v.g); o.start(); v.o.push(o); } v.g.connect(padG); pads.push(v); }
    choirG = ac.createGain(); choirG.gain.value = 0; choirG.connect(body);
    for (let i = 0; i < 3; i++) { const o = ac.createOscillator(); o.type = 'sawtooth'; o.frequency.value = 220; const l = ac.createOscillator(), lg = ac.createGain(); l.frequency.value = 4.6 + i * .5; lg.gain.value = 2.2; l.connect(lg); lg.connect(o.frequency); l.start();
      const vg = ac.createGain(); vg.gain.value = .3; for (const [f, q, g] of [[720, 8, 1], [1150, 9, .55], [2700, 10, .25]]) { const bp = ac.createBiquadFilter(); bp.type = 'bandpass'; bp.frequency.value = f; bp.Q.value = q; const gg = ac.createGain(); gg.gain.value = g; o.connect(bp); bp.connect(gg); gg.connect(vg); } vg.connect(choirG); o.start(); choir.push(o); }
    const loop = () => { const s = ac.createBufferSource(); s.buffer = noiseB; s.loop = true; s.start(); return s; };
    windF = ac.createBiquadFilter(); windF.type = 'bandpass'; windF.frequency.value = 500; windF.Q.value = .5; windG = ac.createGain(); windG.gain.value = 0; loop().connect(windF); windF.connect(windG); windG.connect(body);
    { const f = ac.createBiquadFilter(); f.type = 'lowpass'; f.frequency.value = 85; rumbleG = ac.createGain(); rumbleG.gain.value = 0; loop().connect(f); f.connect(rumbleG); rumbleG.connect(body); }
    { const f = ac.createBiquadFilter(); f.type = 'bandpass'; f.frequency.value = 150; f.Q.value = 1.2; sqG = ac.createGain(); sqG.gain.value = 0; loop().connect(f); f.connect(sqG); sqG.connect(body); }
    breathF = ac.createBiquadFilter(); breathF.type = 'bandpass'; breathF.frequency.value = 900; breathF.Q.value = .9; breathG = ac.createGain(); breathG.gain.value = 0; loop().connect(breathF); breathF.connect(breathG); breathG.connect(body);
    /* a voice heard through a wall: one soft tone with two broad formants, humming a slow tune */
    humO = ac.createOscillator(); humO.type = 'triangle'; humO.frequency.value = 220; humG = ac.createGain(); humG.gain.value = 0; { const l = ac.createOscillator(), lg = ac.createGain(); l.frequency.value = 5; lg.gain.value = 2.5; l.connect(lg); lg.connect(humO.frequency); l.start(); }
    for (const [f, g] of [[320, 1], [760, .5]]) { const bp = ac.createBiquadFilter(); bp.type = 'bandpass'; bp.frequency.value = f; bp.Q.value = 2.5; const gg = ac.createGain(); gg.gain.value = g; humO.connect(bp); bp.connect(gg); gg.connect(humG); } humG.connect(body); humO.start(); }
  const env = (g, t, a, peak, d) => { g.gain.setValueAtTime(.0001, t); g.gain.exponentialRampToValueAtTime(peak, t + a); g.gain.exponentialRampToValueAtTime(.0001, t + a + d); };
  function heart(t, vel, oct, per) { const dub = t + RIDE.clamp(.3 * Math.sqrt(per), .14, .34); for (const [tt, f0, v, len] of [[t, 36 * oct, vel, .2], [dub, 54 * oct, vel * .7, .13]]) {
      const o = ac.createOscillator(), g = ac.createGain(); o.frequency.setValueAtTime(f0, tt); o.frequency.exponentialRampToValueAtTime(f0 * .78, tt + len * .7); env(g, tt, .008, v * .9, len); o.connect(g); g.connect(body); o.start(tt); o.stop(tt + len + .1);
      const h = ac.createOscillator(), hg = ac.createGain(); h.frequency.setValueAtTime(f0 * 2, tt); h.frequency.exponentialRampToValueAtTime(f0 * 1.4, tt + len * .4); env(hg, tt, .005, v * .3, len * .6); h.connect(hg); hg.connect(body); h.start(tt); h.stop(tt + len + .1);
      const n = ac.createBufferSource(), nf = ac.createBiquadFilter(), ng = ac.createGain(); n.buffer = noiseB; nf.type = 'bandpass'; nf.frequency.value = f0 * 3; nf.Q.value = 3; env(ng, tt, .003, v * .16, .03); n.connect(nf); nf.connect(ng); ng.connect(body); n.start(tt, (tt * 7) % 1.5, .1); } }
  function pluck(t, f, v, d, type) { const o = ac.createOscillator(), g = ac.createGain(); o.type = type || 'triangle'; o.frequency.value = f; env(g, t, .006, v, d); o.connect(g); g.connect(body); o.start(t); o.stop(t + d + .1);
    const o2 = ac.createOscillator(), g2 = ac.createGain(); o2.type = 'sine'; o2.frequency.value = f * 2.005; env(g2, t, .004, v * .35, d * .5); o2.connect(g2); g2.connect(body); o2.start(t); o2.stop(t + d); }
  function kick(t, v) { const o = ac.createOscillator(), g = ac.createGain(); o.frequency.setValueAtTime(140, t); o.frequency.exponentialRampToValueAtTime(42, t + .12); env(g, t, .004, v, .22); o.connect(g); g.connect(dry); o.start(t); o.stop(t + .4); }
  function hat(t, v, hp) { const n = ac.createBufferSource(), f = ac.createBiquadFilter(), g = ac.createGain(); n.buffer = noiseB; f.type = 'highpass'; f.frequency.value = hp || 7000; env(g, t, .002, v, .035); n.connect(f); f.connect(g); g.connect(body); n.start(t, (t * 13) % 1.5, .08); }
  function bass(t, f, v, d) { const o = ac.createOscillator(), fl = ac.createBiquadFilter(), g = ac.createGain(); o.type = 'sawtooth'; o.frequency.value = f; fl.type = 'lowpass'; fl.frequency.setValueAtTime(900, t); fl.frequency.exponentialRampToValueAtTime(160, t + d); env(g, t, .01, v, d); o.connect(fl); fl.connect(g); g.connect(body); o.start(t); o.stop(t + d + .1); }
  function bell(k, v, when) { if (!ac) return; const t = when || ac.currentTime + .02, f0 = mtof(62 + [0, 7, 12, 4, 9][((k % 5) + 5) % 5]); [[1, 1, 3.2], [2.76, .5, 2.2], [5.4, .25, 1.3], [8.93, .12, .8]].forEach(([m, a, d]) => { const o = ac.createOscillator(), g = ac.createGain(); o.frequency.value = f0 * m; env(g, t, .004, (v || .4) * a * .5, d); o.connect(g); g.connect(body); o.start(t); o.stop(t + d + .1); }); }
  function swell(g, t, peak, up, down) { g.gain.cancelScheduledValues(t); g.gain.setValueAtTime(Math.max(.0001, g.gain.value), t); g.gain.linearRampToValueAtTime(peak, t + up); g.gain.linearRampToValueAtTime(.0001, t + up + down); }
  function onBeat(n, t, per, st, R, E) { const S = SND[st]; stp = n;
    if (st === 2 || st === 3) { heart(t, .34, 2, per); if (n % 2 === 0) heart(t, .85, 1, per * 2); } else heart(t, st === 11 ? .9 : .6, st < 5 ? 1.6 : 1, per);
    if (st === 8) { const off = (1 - RIDE.sstep(.15, .8, R.u)) * .46 * per; heart(t + off, .4, 1.3, per); }
    if (S.kick && !E.gentleSound) { kick(t, .8); if (n % 2) hat(t, .12, 5000); } if (S.hat) { hat(t + per / 2, .1); hat(t + per / 4, .05); hat(t + per * .75, .05); }
    if (S.tick) { hat(t, .1, 3000); hat(t + per / 2, .05, 4200); }
    if (S.pl && hash(n * 7 + st * 131) < S.pl) { const deg = S.mech ? S.sc[n % S.sc.length] : S.sc[Math.floor(hash(n * 13 + st * 7) * S.sc.length)]; pluck(t, mtof(S.root + deg), .11, Math.min(1.6, per * 2.2), S.mech ? 'square' : 'triangle'); }
    if (S.pl2 && hash(n * 3 + 5 + st) < S.pl2) pluck(t + per / 2, mtof(S.root + S.sc[Math.floor(hash(n * 17 + 3) * S.sc.length)]), .07, per * 1.2);
    if (S.bass && n % S.bass === 0) bass(t, mtof(S.ch[0] - (st === 7 ? 0 : 0) + [0, 0, 5, 7][Math.floor(n / S.bass / 2) % 4] * (st === 7 ? 1 : 0)), st === 7 ? .32 : .16, per * S.bass * .85);
    if (S.hum && n % 4 === 0) { const walk = [0, 2, 4, 2, 0, -3, 0, 4, 7, 4, 2, 0]; humNote = walk[Math.floor(n / 4) % walk.length]; humO.frequency.setTargetAtTime(mtof(57 + humNote), t, .12); swell(humG, t, S.hum, per * 1.2, per * 2.6); }
    if (st === 0 || (st === 1 && R.u < .88)) { /* two breaths, drawing closer together */ const u = st === 0 ? 0 : R.u; if (n % Math.max(2, Math.round(6 - 4 * u)) === 0) { breathF.frequency.setTargetAtTime(n % 2 ? 700 : 1100, t, .05); swell(breathG, t, .05 + .05 * u, .5 - .25 * u, .9 - .4 * u); } } }
  function station(st) { if (!ac) return; const S = SND[st], t = ac.currentTime; pads.forEach((v, i) => v.o.forEach(o => o.frequency.setTargetAtTime(mtof(S.ch[i]), t, .8))); choir.forEach((o, i) => o.frequency.setTargetAtTime(mtof(S.ch[i + 1] + 12), t, 1.2));
    padG.gain.setTargetAtTime(S.pad, t, 1.5); choirG.gain.setTargetAtTime(S.choir, t, 2); revG.gain.setTargetAtTime(S.rv, t, 1); if (st !== 4) body.frequency.setTargetAtTime(S.lp, t, st === 11 ? 4 : .8); lastSt = st; }
  function cut(st, S) { if (!ac) return; const t = ac.currentTime; bell(st, .5);
    if (st === 3) { /* out: the wall is gone from the sound. One breath in, and a chord. */ body.frequency.cancelScheduledValues(t); body.frequency.setValueAtTime(480, t); body.frequency.exponentialRampToValueAtTime(16000, t + 2.2); breathF.frequency.setValueAtTime(600, t); breathF.frequency.exponentialRampToValueAtTime(2600, t + 1.3); swell(breathG, t, .5, 1.3, .5); [67, 71, 74, 79, 83].forEach((m, i) => pluck(t + 1.5 + i * .09, mtof(m), .16, 3.5)); }
    if (st === 1) [74, 81, 86].forEach((m, i) => pluck(t + i * .12, mtof(m), .12, 3)); }
  function frame(R, E, o) { if (!ac || !started) return; const t = ac.currentTime, st = R.st; master.gain.setTargetAtTime(o.on && !o.paused ? .9 : 0, t, .08); if (o.paused) return; E.gentleSound = o.gentle;
    if (R.hr > 0) { const rate = R.hr / 60, until = (1 - R.beat) / rate; if (until < .13 && R.beats + 1 !== lastBeat) { lastBeat = R.beats + 1; onBeat(lastBeat, t + until, 1 / rate, st, R, E); } }
    else if ((st === 0 || st === 1) && !R.done) { /* before there is a heart, a slow clock stands in for it */ const per = st === 0 ? 1.0 : lerp(1.0, .55, R.u), n = Math.floor(R.t / per); if (n !== lastBeat) { lastBeat = n; if (st === 0) { onBeat(n, t + .02, per, st, R, E); } else { const S = SND[1]; if (R.u < .88) { heart(t + .02, .25 * R.u, 1, per); if (n % 2) heart(t + .02 + per * .37, .2 * R.u, 1.25, per); } onBeatBreath(n, t, R); } } }
    const v = Math.abs(R.v); windG.gain.setTargetAtTime(Math.min(.5, v * v / 1500) * (st >= 4 && st <= 10 ? 1 : .15), t, .15); windF.frequency.setTargetAtTime(350 + v * 45, t, .2); rumbleG.gain.setTargetAtTime(Math.min(.9, v / 26) * (st === 2 ? 0 : 1), t, .15);
    sqG.gain.setTargetAtTime(st === 3 ? (R.squeeze || 0) * .7 : 0, t, .12);
    const m = R.tr.meta[Math.min(R.tr.N - 1, Math.floor(R.s / .5))]; if (m.tag === 'lift' && Math.floor(R.s / .7) !== liftS) { liftS = Math.floor(R.s / .7); hat(t + .01, .16, 2400); }
    if (st === 10) body.frequency.setTargetAtTime(lerp(9000, 3200, R.u), t, .5); if (st === 11) { body.frequency.setTargetAtTime(lerp(2600, 220, RIDE.sstep(.2, .95, R.u)), t, .5); padG.gain.setTargetAtTime(SND[11].pad * (1 - RIDE.sstep(.5, .98, R.u)), t, .3); choirG.gain.setTargetAtTime(SND[11].choir * (1 - RIDE.sstep(.6, .98, R.u)), t, .3); }
    if (R.done) { padG.gain.setTargetAtTime(0, t, .5); choirG.gain.setTargetAtTime(0, t, .5); } }
  function onBeatBreath(n, t, R) { const u = R.u; if (u < .88 && n % Math.max(2, Math.round(6 - 4 * u)) === 0) { breathF.frequency.setTargetAtTime(n % 4 < 2 ? 700 : 1100, t, .05); swell(breathG, t, .04 + .07 * u, .5 - .25 * u, .9 - .4 * u); } }
  return { start(on) { if (!ac) { try { init(); } catch (e) { return; } } ac.resume(); started = true; lastBeat = -1; station(0); },
    frame, station, cut, bell, threads() { if (!ac) return; const t = ac.currentTime; body.frequency.cancelScheduledValues(t); body.frequency.setTargetAtTime(5200, t, 1.5); for (let k = 0; k < 150; k++) { const tt = t + .3 + Math.pow(hash(k * 7 + 1), .7) * 9.4; hat(tt, .02 + .05 * hash(k * 3 + 2) * (tt - t) / 9, 1800 + 5000 * hash(k + 9)); }
      [38, 45, 50, 54, 57, 62, 66, 69].forEach((m, i) => pluck(t + 1.2 + i * 1.05, mtof(m), .07, 4.5)); bell(0, .5, t + 10.2); bell(2, .35, t + 10.5); },
    tap() { if (ac) hat(ac.currentTime + .01, .12, 1800); }, stopAll() { if (!ac) return; const t = ac.currentTime; padG.gain.setTargetAtTime(0, t, .6); choirG.gain.setTargetAtTime(0, t, .6); windG.gain.setTargetAtTime(0, t, .2); rumbleG.gain.setTargetAtTime(0, t, .2); },
    ctx: () => ac, debug: () => ({ lastBeat, lastSt, stp }) };
})();
