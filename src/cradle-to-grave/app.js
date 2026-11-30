/* ───────────────────────── the ride: the clock, the rider's hands on it, and each frame ───────────────────────── */
const CUES = [
  /* queue */     [[.02, 'Before the ride, a queue. Everyone here is waiting for someone.'], [.45, 'Eternity is in love\nwith the productions of time.', 'William Blake']],
  /* source */    [[.06, 'Nothing yet.'], [.3, 'One point, with no size. You can only ever come halfway.'], [.62, 'Where, and when, have you always been?']],
  /* womb */      [[.04, 'There is a Void, outside of Existence, which if enterd into\nEnglobes itself & becomes a Womb', 'William Blake, Jerusalem'], [.24, 'Two hearts. Hers, and a faster one. The faster one is yours.'], [.5, 'Light comes through the wall. Sound comes through, low and soft.'], [.74, 'You push out. Something pushes back. Nobody begins alone.']],
  /* birth */     [[.08, 'It squeezes, and lets go. It squeezes again.'], [.5, 'A doorway has no thickness. It is where before turns into after.'], [.86, 'Breathe in.']],
  /* held */      [[.03, 'I have no name\nI am but two days old', 'William Blake, Infant Joy'], [.1, 'New eyes see a hand’s length, and little colour. A face is two eyes and a mouth.'], [.24, 'The fall is caught.'], [.38, 'At first there is no edge to it. She is a mirror. Look about, and she looks with you.'], [.6, 'Behind her, the one who held her. And behind her, another.'], [.8, 'It goes dark. Then she is there. It goes further.']],
  /* play */      [[.04, 'The rails are not there until you arrive.'], [.3, 'Did you make it, or did you find it?'], [.72, 'We will never ask. Made, and found. Both.'], [.9, 'In that space is all of play.']],
  /* compasses */ [[.04, 'May God us keep\nFrom Single vision & Newtons sleep', 'William Blake'], [.22, 'Straight lines. Square corners. One right answer.'], [.55, 'Everything here is measured.']],
  /* forge */     [[.0, 'Tyger Tyger, burning bright,\nIn the forests of the night', 'William Blake'], [.3, 'Everyone is watching you.'], [.46, 'Without Contraries is no progression.', 'William Blake'], [.62, 'Nobody is watching. Each of them thinks the eyes are on them.'], [.8, 'Energy is Eternal Delight.', 'William Blake'], [.93, 'Breathe out.']],
  /* other */     [[.04, 'Someone rides beside you. Made the way you are, in another colour.'], [.2, 'Two hearts again. Listen to them find each other.'], [.4, 'He who binds to himself a joy\nDoes the winged life destroy', 'William Blake'], [.66, 'But he who kisses the joy as it flies\nLives in eternity’s sun rise', 'William Blake'], [.88, 'The most sublime act is to set another before you.', 'William Blake']],
  /* weight */    [[.04, 'The one who was held, holds.'], [.3, 'Add your weight when it is needed. Take it away when it is not.'], [.62, 'Good enough. Not perfect.'], [.84, 'There it is, the whole way you came. It was never in a line.']],
  /* evening */   [[.04, 'In seed time learn, in harvest teach, in winter enjoy.', 'William Blake'], [.2, 'A ring for each place behind you. The wide ones are coming back to you.'], [.5, 'What you turned to look at is what returns.'], [.8, 'We carry our history at our surface.']],
  /* death */     [[.04, 'Everyone you met is here. Like you, and different.'], [.34, 'Only what ends can be kept.'], [.6, 'The heart slows.'], [.82, 'The centre never moved.']]
];
const AFTER = { 4: { '-1': 'You reached, and it was there.', '1': 'You rested, and were held.' }, 5: { '-1': 'Made, and found. Both.', '1': 'Found, and made. Both.' }, 6: { '-1': 'You took the measure of it.', '1': 'You left it unmeasured.' }, 7: { '-1': 'Fire.', '1': 'And the Lamb was made by the same hand.' }, 8: { '-1': 'You held on to it.', '1': 'You let it fly.' }, 9: { '-1': 'You kept your weight on.', '1': 'You took your weight away. Look how it goes.' } };
let R = null, phase = 'start', paused = false, gentle = matchMedia('(prefers-reduced-motion: reduce)').matches, soundOn = true, T = 0, frameNo = 0, lastSt = -1, flash = 0, blank = 0, endT = 0, m0next = null, lap = 0;
const look = { y: 0, p: 0, ty: 0, tp: 0, drag: false }, keys = {}, E = { t: 0, dt: 0, st: 0, u: 0, s: 0, pos: new V3(), look, beat: 0, beatM: 0, R: null, spark: 0 };
const fr = { p: [0, 0, 0], t: [0, 0, 0], u: [0, 0, 0], r: [0, 0, 0] }, bx = new V3(), by = new V3(), bz = new V3(), cm = new THREE.Matrix4(), wUp = new V3(0, 1, 0), tmpC = new THREE.Color(), camW = new V3(), av = new V3();
let ponzo = 0, mycT = 0, ownPsi = 0, satNow = 1, blurPx = .016, subT = 0, subKey = '', titleT = 0, cueI = -1, taps = [], tapOn = false, focusNow = 12, apNow = .3;
function say(text, cite, hold) { $('sub').innerHTML = ''; $('sub').appendChild(document.createTextNode(text)); if (cite) { const c = document.createElement('cite'); c.textContent = cite; $('sub').appendChild(c); } $('sub').dataset.on = '1'; subT = hold || Math.max(4.5, text.length * .075); }
function newRide() { mycT = 0; ponzo = 0; R = RIDE.newRide(TR, { q: CARS[carKind].q, m0: m0next || [.81, .56, .53] }); E.R = R; lastSt = -1; cueI = -1; SETS.forEach(s => { if (s.free !== undefined) s.free = 0; }); while (tokens.length) carBody.remove(tokens.pop()); }
function setPhase(p) { phase = p; document.body.dataset.phase = p; $('start').hidden = p !== 'start'; $('queue').hidden = p !== 'queue'; $('end').hidden = p !== 'end'; }
function applyPal(a, b, k) { const L = (x, y) => lerp(x, y, k);
  skyU.uZen.value.copy(a.zen).lerp(b.zen, k); skyU.uHor.value.copy(a.hor).lerp(b.hor, k); skyU.uGnd.value.copy(a.gnd).lerp(b.gnd, k); skyU.uSunCol.value.copy(a.sunCol).lerp(b.sunCol, k); skyU.uSun.value.copy(a.sun).lerp(b.sun, k).normalize();
  skyU.uStars.value = L(a.stars, b.stars); skyU.uCloud.value = L(a.cloud, b.cloud); skyU.uRays.value = L(a.rays, b.rays); skyU.uGain.value = L(a.gain, b.gain);
  SU.uFogCol.value.copy(a.fog).lerp(b.fog, k); SU.uFogDen.value = L(a.den, b.den); scene.fog.color.copy(SU.uFogCol.value); scene.fog.density = SU.uFogDen.value;
  key.color.copy(skyU.uSunCol.value); key.intensity = L(a.sunI, b.sunI); fill.color.copy(skyU.uHor.value); fill.groundColor.copy(skyU.uGnd.value); fill.intensity = L(a.hemi, b.hemi);
  gndU.uA.value.copy(a.ga).lerp(b.ga, k); gndU.uB.value.copy(a.gb).lerp(b.gb, k); gndU.uGrid.value = L(a.grid || 0, b.grid || 0); gndU.uSea.value = L(a.sea || 0, b.sea || 0); gndU.uEmber.value = L(a.ember || 0, b.ember || 0);
  return { expo: L(a.expo, b.expo), focus: L(a.focus, b.focus), ap: L(a.ap, b.ap), fov: L(a.fov, b.fov) }; }
function onEvent(e) {
  if (e.type === 'choice') { addToken(e.st, e.choice, e.given); AUDIO && AUDIO.bell(e.choice > 0 ? 1 : 0, .5); say(e.given ? 'The way was given.' : AFTER[e.st][String(e.choice)], null, 4.5); $('choice').hidden = true; }
  if (e.type === 'cut') { if (!ST[e.st].choice) addToken(e.st, 0, true); { const tk = tokens.find(x => x.userData.st === e.st); if (tk) tk.userData.S = e.S; } blank = .14; flash = e.st === 3 ? 1.6 : (e.st === 1 ? .0 : .25); AUDIO && AUDIO.cut(e.st, e.S); }
  if (e.type === 'end') { endT = .001; } }
function advance(dt) {
  T += dt; E.t = T; E.dt = dt; SU.uT.value = T;
  if (R && phase === 'ride' && !paused) { R.input.gazeRate = ownPsi / Math.max(dt, 1e-3); ownPsi = 0; R.input.lean = keys.lean || 0; let left = Math.min(dt, .1) * (gentle ? .72 : 1); while (left > 1e-6) { const h = Math.min(left, 1 / 120); R.step(h); left -= h; } for (const e of R.events.splice(0)) onEvent(e); }
  else if (R) { R.t += 0; }
  const st = R.st, u = R.u; E.st = st; E.u = u; E.s = R.s;
  /* where the carriage is, and which way is up for the rider */
  RIDE.frame(TR, R.s, fr); const lat = R.fork * FORKW; bz.fromArray(fr.t); by.fromArray(fr.u); bx.fromArray(fr.r).negate();
  if (gentle) { if (Math.abs(bz.y) < .92) { bx.crossVectors(wUp, bz).normalize(); by.crossVectors(bz, bx).normalize(); } }
  car.position.set(fr.p[0] + fr.r[0] * lat, fr.p[1] + fr.r[1] * lat, fr.p[2] + fr.r[2] * lat); cm.makeBasis(bx, by, bz); car.quaternion.setFromRotationMatrix(cm); E.pos.copy(car.position);
  /* the rider's head: it goes where the hand drags it, and otherwise drifts towards whatever is worth looking at */
  if (!look.drag) { let wy = 0, wp = 0; if (E.attn && E.attnW > 0) { av.copy(E.attn).sub(car.position); const lx = av.dot(bx), ly = av.dot(by) - 1.36, lz = av.dot(bz); wy = RIDE.clamp(Math.atan2(lx, lz), -1.5, 1.5) * E.attnW; wp = -RIDE.clamp(Math.atan2(ly, Math.hypot(lx, lz)), -.5, .95) * E.attnW; }
    const kk = 1 - Math.pow(.2, dt); look.ty += (wy - look.ty) * kk; look.tp += (wp - look.tp) * kk; } E.attn = null; E.attnW = 0; E.dim = 0; look.y += (look.ty - look.y) * Math.min(1, dt * 9); look.p += (look.tp - look.p) * Math.min(1, dt * 9);
  const shake = gentle ? 0 : Math.min(1, Math.abs(R.v) / 30), rock = st === 2 ? 1 : 0;
  camera.position.set(Math.sin(T * 31) * .004 * shake + rock * .03 * Math.sin(T * .5), 1.36 + Math.sin(T * 37) * .004 * shake - RIDE.clamp((R.g - 1) * .012, -.03, .05) * (gentle ? 0 : 1) + rock * .02 * Math.sin(T * .37), -.2 - (gentle ? 0 : RIDE.clamp((R.along || 0) * .05, -.06, .06)));
  camera.rotation.set(-look.p - .06 + (ASPECT < 1 ? .13 : 0) + (gentle ? 0 : RIDE.clamp(-(R.along || 0) * .03, -.04, .04)) + rock * .02 * Math.sin(T * .31), PI + look.y, (gentle ? 0 : RIDE.clamp(-R.glat * .08, -.12, .12)) + rock * .025 * Math.sin(T * .43), 'YXZ');
  /* light */
  const a = PAL[Math.max(0, st - 1)], b = PAL[st], k = st === 0 ? 1 : RIDE.sstep(0, st === 4 || st === 12 ? .03 : .1, u), look0 = applyPal(a, b, k);
  if (st !== lastSt) { const sv = applyPal(b, b, 1); bakeEnv(); applyPal(a, b, k); lastSt = st; cueI = -1; if (phase === 'ride') { $('title').innerHTML = ''; $('title').appendChild(document.createTextNode(ST[st].title)); const sm = document.createElement('small'); sm.textContent = ['Before', 'Nothing', 'Within', 'Now', 'Birth to one', 'One to five', 'Five to twelve', 'Twelve to twenty', 'Twenty to thirty-five', 'Thirty-five to sixty', 'Sixty to eighty-five', 'After'][st]; $('title').appendChild(sm); $('title').dataset.on = '1'; titleT = 4.2; AUDIO && AUDIO.station(st); } }
  camera.getWorldPosition(camW); SU.uCam.value.copy(camW); sky.position.copy(camW);
  const ng = (k < .5 ? a : b).noground; ground.visible = !ng; ground.position.set(camW.x, lerp(yMin[Math.max(0, st - 1)] - (a.gdrop || 0), yMin[st] - (b.gdrop || 0), k), camW.z);
  key.position.copy(car.position).addScaledVector(skyU.uSun.value, 45); key.target.position.copy(car.position);
  /* the heart, as a pulse the pictures can use */
  E.beat = R.hr > 0 ? Math.exp(-R.beat * 5.5) : 0; const mph = ((R.beats % 2) + R.beat) / 2; E.beatM = (st === 2 || st === 3) && R.hr > 0 ? Math.exp(-mph * 4.5) + .5 * Math.exp(-Math.abs(mph - .3) * 14) : 0; SU.uBeat.value = E.beat; SU.uBeatM.value = E.beatM;
  SU.uHead.value = R.s; SU.uAhead.value = st === 5 ? lerp(11, 60, RIDE.sstep(.8, 1, u)) : (st === 4 && u > .9 ? lerp(900, 11, RIDE.sstep(.9, 1, u)) : 900);
  { const tm = tiesOf[5], ss = tm.userData.s, lim = R.s + SU.uAhead.value; let c = ss.length; if (st <= 5) { c = 0; while (c < ss.length && ss[c] <= lim) c++; } tm.count = c; }
  /* the stations in sight */
  E.spark = st > 1 ? 1 : 0; for (let i = 0; i < NST; i++) { const on = Math.abs(i - st) <= 1 || (i === 0 && phase !== 'ride'); SETS[i].g.visible = on; railsOf[i].visible = Math.abs(i - st) <= 1; if (on) SETS[i].update(E); }
  if (st === 1 || st === 2) SETS[2].g.visible = st === 2 || u > .9; if (st === 2) { SETS[3].g.visible = railsOf[3].visible = u > .82; } if (st === 1) SETS[0].g.visible = u < .25; if (st === 11) SETS[10].g.visible = u < .08; if (st === 5) SETS[6].g.visible = u > .55;
  /* the body: hands that grow and age, the light you carry, the marks */
  const age = R.age, hs = age < 0 ? .34 : age < 20 ? lerp(.4, 1, RIDE.sstep(0, 18, age)) : lerp(1, .93, RIDE.sstep(60, 86, age)); hands.forEach((h, i) => { h.scale.setScalar(hs); h.position.y = .86 + .04 * hs + (st === 7 && !gentle ? .0 : 0); h.rotation.z = (i ? 1 : -1) * .0; });
  if (handM) { const cc = CARS[carKind].color, old = RIDE.sstep(55, 86, age), h = {}; tmpC.setRGB(cc[0] * .62, cc[1] * .62, cc[2] * .62).getHSL(h); handM.color.setHSL(h.h, Math.min(1, h.s * 1.15) * (1 - .55 * old), h.l + .05 * old); }
  const m = R.regen.m, lit = st >= 2 ? 1 : E.spark, dying = st === 11 ? 1 - RIDE.sstep(.5, .98, u) : 1; lantern.material.color.setRGB(m[0] * 1.8 * lit * dying + .02, m[1] * 1.8 * lit * dying + .02, m[2] * 1.8 * lit * dying + .02); lanternG.material.uniforms.uCol.value.setRGB(m[0], m[1], m[2]); lanternG.material.uniforms.uGain.value = (.45 + .25 * E.beat) * lit * dying; lanternL.color.setRGB(m[0], m[1], m[2]); lanternL.intensity = (1.3 + .5 * E.beat) * lit * dying;
  tokens.forEach((t, i) => { const a2 = RIDE.clamp((T - t.userData.born) / .8, 0, 1), e = 1 - Math.pow(1 - a2, 3); t.scale.setScalar(e * (1 + .25 * Math.sin(a2 * PI)) * (1 + .45 * Math.min(2.5, t.userData.S || 0))); t.rotation.y = (1 - e) * 4 + i; t.position.x = .5 - i * .1; });
  /* words */
  if (phase === 'ride' && !paused) { const cues = CUES[st]; let j = -1; for (let i = 0; i < cues.length; i++) if (u >= cues[i][0]) j = i; if (j > cueI) { cueI = j; say(cues[j][1], cues[j][2]); }
    const cp = forkAt[st]; const near = cp > 0 && R.s > cp - 96 && R.s < cp - 26 && !R.choices[st]; if (near && $('choice').hidden) { $('cl').textContent = ST[st].choice[0]; $('cr').textContent = ST[st].choice[1]; $('choice').hidden = false; keys.lean = 0; } if (!near && !$('choice').hidden) $('choice').hidden = true;
    $('cl').setAttribute('aria-pressed', String(R.choice < 0)); $('cr').setAttribute('aria-pressed', String(R.choice > 0));
    const hT = st === 6 ? R.holdT : 0, stage = hT > 9.6 ? 4 : hT > 7.2 ? 3 : hT > 4.2 ? 2 : hT > 1.2 ? 1 : 0; if (stage !== ponzo && !R.held) { ponzo = stage; if (stage === 1) say('Which gold bar is longer?', null, 3.2); if (stage === 2) say('The compasses take the measure of one.', null, 3); if (stage === 3) say('And of the other. The same.\nYour eye was not wrong. It was reading depth.', null, 4); }
    const wantTap = st === 6 && R.holdT > 9.6 && !R.held; if (wantTap !== tapOn) { tapOn = wantTap; $('tap').hidden = !tapOn; if (tapOn) { taps = []; $('tapo').textContent = ''; say('Now something no compass reaches. Find your own pulse.', null, 6); } } }
  if (subT > 0) { subT -= dt; if (subT <= 0) $('sub').dataset.on = '0'; } if (titleT > 0) { titleT -= dt; if (titleT <= 0) $('title').dataset.on = '0'; }
  /* lens */
  const wide = ASPECT < 1 ? 1.28 : 1, fov = (look0.fov + (gentle ? 0 : RIDE.clamp(Math.abs(R.v) / 31, 0, 1) * 12)) * wide; camera.fov += (fov - camera.fov) * Math.min(1, dt * 3); camera.updateProjectionMatrix();
  focusNow = look0.focus; apNow = look0.ap; satNow = 1; blurPx = .016;
  if (st === 4) { const nb = 1 - RIDE.sstep(.05, .5, u); focusNow = lerp(look0.focus, .3, nb); apNow = lerp(look0.ap, 3, nb); blurPx = lerp(.016, .05, nb); satNow = 1 - .85 * (1 - RIDE.sstep(.05, .4, u)); }   /* new eyes */ blank = Math.max(0, blank - dt); flash = Math.max(0, flash - dt * (st === 4 ? .7 : 2.5));
  let ex = look0.expo; if (st === 11) ex *= 1 - RIDE.sstep(.72, 1, u); if (endT > 0) { endT += dt; const gk = RIDE.clamp((endT - 3) / 9.5, 0, 1); ex = endT < 3 ? 0 : .8 * RIDE.sstep(3, 4.5, endT); myc.visible = endT > 3; myc.material.uniforms.uGrow.value = Math.pow(gk, .8) * 1.02; key.intensity = 0; fill.intensity = .04; lanternL.color.setRGB(.7, .76, .85); lanternL.intensity = 1.6 * gk; focusNow = 2.2; apNow = .25;
    if (endT > 3 && !mycT) { mycT = 1; AUDIO && AUDIO.threads(); say('What it was becomes what the next one stands on.', null, 7); } if (endT > 11.8) flash = Math.max(flash, (endT - 11.8) * .45); if (endT > 13.4 && phase === 'ride') { finish(); myc.visible = false; flash = 0; } } else if (myc.visible) myc.visible = false; if (st === 1) ex *= RIDE.sstep(0, .1, u) * .0 + 1; E.expo = blank > 0 ? ex * .0 : ex * (1 - .97 * (E.dim || 0));
  AUDIO && AUDIO.frame(R, E, { paused: paused || phase !== 'ride', gentle, on: soundOn });
  if (frameNo % 4 === 0 && phase === 'ride') hud();
}
function hud() { $('hr').textContent = R.hr > 0 ? Math.round(R.hr) : '·'; const a = R.age; $('age').textContent = R.st < 2 ? '·' : a < 0 ? Math.round((a + .75) / .75 * 40) + ' wk' : a < 2 ? Math.round(a * 12) + ' mo' : String(Math.floor(a));
  $('dot').style.transform = 'scale(' + (.6 + .55 * E.beat).toFixed(2) + ')'; $('dot').style.opacity = (R.hr > 0 ? .5 + .5 * E.beat : .15).toFixed(2);
  const c = $('arc').getContext('2d'), f = RIDE.clamp(R.short / RIDE.CSTAR, 0, 1), sv = RIDE.clamp(R.Snow / RIDE.CSTAR, 0, 1); c.clearRect(0, 0, 88, 88); c.lineWidth = 6; c.strokeStyle = 'rgba(241,223,174,.25)'; c.beginPath(); c.arc(44, 48, 36, PI, TAU); c.stroke(); c.strokeStyle = '#e0ae35'; c.beginPath(); c.arc(44, 48, 36, PI, PI + PI * f); c.stroke();
  c.strokeStyle = 'rgba(42,167,155,.25)'; c.beginPath(); c.arc(44, 48, 24, PI, TAU); c.stroke(); if (sv > 0) { c.strokeStyle = '#2aa79b'; c.beginPath(); c.arc(44, 48, 24, PI, PI + PI * sv); c.stroke(); } }
function finish() { setPhase('end'); const w = R.regen.w, rows = R.occ.map((o, j) => ({ o, w: w[j + 1] })).sort((x, y) => y.w - x.w); m0next = R.regen.m.slice(); lap++;
  $('endline').textContent = 'What you carry into the next one, by weight. Recency × how much you looked about.';
  $('endt').innerHTML = '<tr><th>Station</th><th>Path over the shortest (S)</th><th>Weight</th></tr>' + rows.slice(0, 12).map(r => '<tr><td><i style="background:rgb(' + r.o.phi.map(v => Math.round(v * 255)).join(',') + ')"></i>' + ST[r.o.st].title + (r.o.choice ? ' · ' + ST[r.o.st].choice[r.o.choice < 0 ? 0 : 1] + (r.o.given ? ' (given)' : '') : '') + '</td><td>' + r.o.S.toFixed(2) + '</td><td>' + (r.w * 100).toFixed(1) + '%</td></tr>').join('') + '<tr><td>What you began with</td><td>·</td><td>' + (w[0] * 100).toFixed(1) + '%</td></tr>';
  $('endnote').textContent = 'Measured from this ride. q = ' + R.q + ' is a setting, chosen with the carriage. The ride took ' + Math.floor(R.t / 60) + ' minutes ' + Math.round(R.t % 60) + ' seconds and your heart beat ' + R.beats + ' times.'; AUDIO && AUDIO.stopAll(); }
/* ── one frame of picture ── */
function draw() { frameNo++; shared.uSeed.value.set(1, 2, 3);
  renderer.setRenderTarget(rt.scene); renderer.render(scene, camera); const PM = camera.projectionMatrix.elements;
  for (const m of [aoMat, prepMat]) { m.uniforms.tDepth.value = rt.scene.depthTexture; m.uniforms.uNear.value = camera.near; m.uniforms.uFar.value = camera.far; m.uniforms.uProj.value.set(PM[0], PM[5]); m.uniforms.uRes.value.copy(U.uRes.value); }
  tri.material = aoMat; renderer.setRenderTarget(rt.ao); renderer.render(postScene, postCam);
  prepMat.uniforms.tColor.value = rt.scene.texture; prepMat.uniforms.tAO.value = rt.ao.texture; prepMat.uniforms.uFocus.value = focusNow; prepMat.uniforms.uAperture.value = apNow;
  tri.material = prepMat; renderer.setRenderTarget(rt.prep); renderer.render(postScene, postCam);
  dofMat.uniforms.tPrep.value = rt.prep.texture; dofMat.uniforms.uMaxPx.value = U.uRes.value.y * blurPx; dofMat.uniforms.uStep.value = Math.max(1.1, U.uRes.value.y / 820);
  tri.material = dofMat; renderer.setRenderTarget(rt.dof); renderer.render(postScene, postCam);
  finMat.uniforms.tDof.value = rt.dof.texture; finMat.uniforms.uFilm.value.set((rnd(frameNo, 50) - .5) * .5, (rnd(frameNo, 51) - .5) * .5, rnd(frameNo, 52) * 100); finMat.uniforms.uExpo.value = E.expo; finMat.uniforms.uFlash.value = flash; finMat.uniforms.uSat.value = satNow;
  tri.material = finMat; renderer.setRenderTarget(null); renderer.render(postScene, postCam); }
/* ── controls ── */
const press = (id, fn) => $(id).addEventListener('click', fn);
Object.keys(CARS).forEach(kd => { const b = document.createElement('button'); b.type = 'button'; b.className = 'btn'; b.dataset.k = kd; b.innerHTML = CARS[kd].name + '<span>' + CARS[kd].line + ' q = ' + CARS[kd].q + '</span>'; b.onclick = () => { buildCar(kd); document.querySelectorAll('#cars .btn').forEach(x => x.setAttribute('aria-pressed', String(x === b))); AUDIO && AUDIO.bell(Object.keys(CARS).indexOf(kd), .4); }; $('cars').appendChild(b); });
function toQueue(quiet) { soundOn = !quiet; $('sound').setAttribute('aria-pressed', String(soundOn)); $('sound').textContent = soundOn ? 'Sound on' : 'Sound off'; AUDIO && AUDIO.start(soundOn); newRide(); setPhase('queue'); document.querySelector('#cars .btn[data-k="' + carKind + '"]').setAttribute('aria-pressed', 'true'); }
press('begin', () => toQueue(false)); press('beginQuiet', () => toQueue(true));
press('board', () => { setPhase('ride'); R.q = CARS[carKind].q; R.regen = RIDE.regenerate([], R.m0, R.q); R.go(); lastSt = -1; });
press('again', () => { endT = 0; newRide(); setPhase('ride'); R.go(); AUDIO && AUDIO.start(soundOn); });
press('pause', () => { paused = !paused; $('pause').textContent = paused ? 'Go on' : 'Pause'; });
press('sound', () => { soundOn = !soundOn; $('sound').setAttribute('aria-pressed', String(soundOn)); $('sound').textContent = soundOn ? 'Sound on' : 'Sound off'; });
press('gentle', () => { gentle = !gentle; $('gentle').setAttribute('aria-pressed', String(gentle)); }); $('gentle').setAttribute('aria-pressed', String(gentle));
for (const id of ['aboutb', 'aboutb2', 'aboutb3']) press(id, () => { $('about').hidden = false; if (phase === 'ride' && !paused) $('pause').click(); }); press('close', () => $('about').hidden = true); $('about').addEventListener('click', e => { if (e.target === $('about')) $('about').hidden = true; });
press('cl', () => { keys.lean = -1; }); press('cr', () => { keys.lean = 1; });
press('tapb', () => { const n = performance.now(); taps.push(n); if (taps.length > 8) taps.shift(); if (taps.length >= 4) { const span = (taps[taps.length - 1] - taps[0]) / (taps.length - 1); $('tapo').textContent = 'Yours: ' + Math.round(60000 / span) + ' a minute. The ride’s: ' + Math.round(R.hr) + '.'; } AUDIO && AUDIO.tap(); });
addEventListener('keydown', e => { if (e.key === 'Escape') $('about').hidden = true; if (phase !== 'ride' || (e.target.closest && e.target.closest('button,a,input'))) { if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return; }
  if (e.key === 'ArrowLeft' || e.key === 'a') keys.lean = -1; if (e.key === 'ArrowRight' || e.key === 'd') keys.lean = 1; if (e.code === 'Space') { e.preventDefault(); $('pause').click(); } });
{ let px = 0, py = 0; canvas.addEventListener('pointerdown', e => { look.drag = true; px = e.clientX; py = e.clientY; canvas.setPointerCapture(e.pointerId); canvas.style.cursor = 'grabbing'; });
  canvas.addEventListener('pointermove', e => { if (!look.drag) return; look.ty = RIDE.clamp(look.ty - (e.clientX - px) * .005, -2.4, 2.4); look.tp = RIDE.clamp(look.tp - (e.clientY - py) * .004, -.9, .7); ownPsi += Math.hypot((e.clientX - px) * .005, (e.clientY - py) * .004); px = e.clientX; py = e.clientY; });
  for (const ev of ['pointerup', 'pointercancel']) canvas.addEventListener(ev, () => { look.drag = false; canvas.style.cursor = 'grab'; }); }
addEventListener('resize', () => build()); if (/[?&]q=low/.test(location.search)) budget = 3.5e5;
/* ── begin ── */
buildCar('cradle'); newRide(); build(); advance(0);
window.PIECE = { name: 'cradle-to-grave', ride: () => R, run(secs, dt) { dt = dt || 1 / 30; paused = false; for (let t = 0; t < secs && phase === 'ride'; t += dt) advance(dt); return this.state(); }, lean(v) { keys.lean = v; }, draw() { draw(); renderer.getContext().finish(); return { endT, holdT: R.holdT, phase }; }, gaze(rad) { ownPsi += rad; }, audio: () => AUDIO && AUDIO.debug(), state: () => ({ phase, st: R.st, u: R.u, s: R.s, v: R.v, hr: R.hr, age: R.age, C: R.C, t: R.t, occ: R.occ.length }),
  seek(st, u, opts) { opts = opts || {}; $('start').hidden = true; if (phase !== 'ride') { setPhase('ride'); } newRide(); R.go(); let n = 0; while ((R.st < st || (R.st === st && R.u < u)) && !R.done && n++ < 4e5) { if (opts.lean) R.input.lean = opts.lean; R.step(1 / 60); for (const e of R.events.splice(0)) onEvent(e); } paused = true; if (opts.look) { look.ty = look.y = opts.look[0]; look.tp = look.p = opts.look[1]; look.drag = true; } else { look.drag = false; look.ty = look.y = look.tp = look.p = 0; } blank = 0; flash = 0; for (let i = 0; i < 40; i++) advance(1 / 10); subT = 0; $('sub').dataset.on = '0'; camera.fov = PAL[R.st].fov * (ASPECT < 1 ? 1.28 : 1); camera.updateProjectionMatrix(); blank = 0; flash = 0; E.expo = Math.max(E.expo, 0); draw(); renderer.getContext().finish(); return this.state(); } };
if (TEST) { draw(); return; }
let last = performance.now(), slow = 0;
function tick(now) { requestAnimationFrame(tick); const dt = Math.min((now - last) / 1000, .1); last = now; if (document.hidden) return; const t0 = performance.now(); advance(dt); draw();
  if (frameNo % 3 === 0) { renderer.getContext().finish(); const ms = performance.now() - t0; if (ms > 34) { if (++slow > 8 && budget > 3.5e5) { budget *= .75; slow = 0; build(); } } else slow = Math.max(0, slow - 1); } }
requestAnimationFrame(tick);
