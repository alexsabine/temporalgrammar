/* Three potters, one lump. Each is a list of moves run through the same model as your own hands.
   The potter with a design works to a shape of their own. The good-enough potter works to the shape the clay gives
   most easily. The absent one starts the wheel and leaves. */
(function (root) {
  const lerp = (a, b, t) => a + (b - a) * t, ss = t => t * t * (3 - 2 * t), val = (v, t) => Array.isArray(v) ? lerp(v[0], v[1], ss(t)) : v;
  const GUESS = { name: 'a tall jar', H: 2.4, r: u => .76 + .08 * Math.sin(Math.PI * Math.max(0, Math.min(1, u))) };
  const DESIGN = { name: 'a tall, narrow bottle', H: 2.9, r: u => { u = Math.max(0, Math.min(1, u)); return .68 + .22 * Math.sin(Math.PI * Math.pow(u, .7)) * (1 - .5 * u) - .2 * u; } };
  const START = [
    { d: 2.0, w: 3.0, key: 'spin' },
    { d: 2.0, w: 3.0, hand: { type: 'out', yAbs: [.5, .5], R: [1.08, .88] }, key: 'centre' },
    { d: 4.2, w: 3.0, hand: { type: 'out', yAbs: [.5, .5], R: .88 }, key: 'centre' },
    { d: 1.4, w: 3.0, hand: { type: 'out', yAbs: [.5, .5], R: [.88, 1.12] }, key: 'ease' },
    { d: 1.5, w: 2.6, key: 'still' },
    { d: 3.2, w: 2.4, hand: { type: 'top', yAbs: [1.0, .17], R: .26 }, key: 'open' },
    { d: 2.2, w: 2.4, hand: { type: 'top', yAbs: [.17, .17], R: [.26, .5] }, key: 'open2' },
    { d: 1.0, w: 2.0, key: 'inside' }
  ];
  const END = [{ d: 2.6, w: [1.0, 0], key: 'slow' }, { d: 2.4, w: 0, key: 'cut', cut: true }, { d: 2.6, w: 0, key: 'free', cut: true }];
  const SCRIPTS = {
    good: START.concat([
      { d: 1.6, w: 1.8, key: 'feel' },
      { d: 3.4, w: 1.8, shape: { pull: .34 }, key: 'follow' }, { d: .6, w: 1.8, key: 'follow', water: true },
      { d: .5, w: 1.8, key: 'wobble', bump: .09 }, { d: 1.2, w: 1.8, key: 'wobble' },
      { d: 4.0, w: 1.8, hold: [0, .8], key: 'lend' }, { d: 1.6, w: 1.7, hold: [.8, 0], key: 'lend_ease' },
      { d: 3.6, w: 1.6, shape: { a: .4 }, learn: true, key: 'learn' }, { d: .6, w: 1.6, key: 'learn' },
      { d: 3.4, w: 1.5, shape: { a: .75 }, learn: true, key: 'follow2' }, { d: .6, w: 1.5, key: 'follow2' },
      { d: 3.4, w: 1.4, shape: { a: 1 }, key: 'follow3' }, { d: .6, w: 1.3, key: 'rings' },
      { d: 3.2, w: 1.2, shape: { a: 1 }, key: 'belly' }, { d: 1.0, w: 1.0, key: 'ease2' }
    ], END),
    design: START.concat([
      { d: 1.6, w: 1.9, key: 'd_plan' },
      { d: 3.4, w: 1.9, shape: { pull: .34 }, key: 'd_pull' }, { d: .6, w: 1.8, key: 'd_pull', water: true },
      { d: 3.4, w: 1.8, shape: { pull: .27 }, key: 'd_pull2' }, { d: .6, w: 1.7, key: 'd_pull2', water: true },
      { d: 3.4, w: 1.6, shape: { pull: .21 }, key: 'd_pull3' }, { d: .6, w: 1.5, key: 'd_pull3' },
      { d: 3.4, w: 1.4, shape: { a: .7 }, key: 'd_shape' }, { d: .5, w: 1.3, key: 'd_shape' },
      { d: 3.4, w: 1.2, shape: { a: 1 }, key: 'd_shape2' }, { d: 1.0, w: 1.0, key: 'd_done' }
    ], END),
    absent: [{ d: 3, w: [0, 2.6], key: 'a_start' }, { d: 6, w: [2.6, 3.6], key: 'a_gone' }, { d: 14, w: [3.6, 4.6], key: 'a_gone2' }, { d: 6, w: [4.6, 0], key: 'a_end' }]
  };
  /* The potter's picture of the pot. The one with a design never changes theirs. The good-enough one starts with a guess
     and moves it toward what the clay gives most easily, a little each time the clay resists her or yields to her. */
  function picture(kind, P, st) { if (kind === 'design') return DESIGN; const l = st ? st.lam : 1, W = P.want; return { name: 'the potter’s picture', H: lerp(GUESS.H, W.H, l), r: u => lerp(GUESS.r(u), W.r(u), l) }; }
  function at(kind, time, P, st, dt) {
    const S = SCRIPTS[kind], T = picture(kind, P, st); let t = time; st = st || {};
    for (let mi = 0; mi < S.length; mi++) { const m = S[mi]; if (t < m.d) { const u = t / m.d, w = val(m.w, u), n = P.n(); let hand = null;
        if (m.bump && st.bumped !== mi) { st.bumped = mi; P.bump(m.bump); }
        if (m.learn && dt) st.lam = Math.min(1, (st.lam || 0) + dt * (P.withNow < -.15 ? 1.0 : P.withNow > .3 ? .3 : .05));
        if (m.hand) { const h = m.hand, y = val(h.yAbs, u); hand = { on: true, type: h.type, y, R: val(h.R, u), vy: 0, vR: 0 }; }
        else if (m.hold) hand = { on: true, type: 'hold', y: P.H * .7, R: P.ro[Math.min(n - 1, Math.round(P.H * .7 / P.DY))], weight: val(m.hold, u), vy: 0, vR: 0 };
        else if (m.shape) { const top = P.H, y = lerp(.14, .97, u) * top, j = Math.max(0, Math.min(n - 1, Math.round(y / P.DY))), vy = .85 * top / m.d;
          if (m.shape.pull) { if (P.H < T.H - .08) hand = { on: true, type: 'out', y, R: P.ri[j] + m.shape.pull, vy, vR: 0 }; }
          else { const want = T.r(y / T.H), a = m.shape.a, gap = Math.abs(want - P.ro[j]); let pen = gap * a * .9 + .02;
            if (kind === 'good') pen = Math.min(pen, .3 * Math.max(.05, Math.min(1, P.firmAt(j) * 1.0 / 2.5)));
            else pen = Math.max(pen, .3 * Math.min(1, P.firmAt(j) * 2.2 / 2.5));   // the designer leans on it   // she matches her weight to the wall: Omega near 1
            if (want > P.ro[j] + .025) hand = { on: true, type: 'in', y, R: P.ri[j] + pen, vy: 0, vR: 0 };
            else if (want < P.ro[j] - .025) hand = { on: true, type: 'out', y, R: P.ro[j] - pen, vy: 0, vR: 0 }; } }
        return { w, hand, key: m.key, cut: !!m.cut, water: !!m.water && u < .1, done: false, picture: T }; } t -= m.d; }
    return { w: 0, hand: null, key: kind === 'absent' ? 'a_end' : 'free', cut: kind !== 'absent', done: true, picture: T };
  }
  function when(kind, key) { let t = 0; for (const m of SCRIPTS[kind]) { if (m.key === key) return t; t += m.d; } return t; }
  const api = { SCRIPTS, at, DESIGN, GUESS, picture, when, total: k => SCRIPTS[k].reduce((s, m) => s + m.d, 0) };
  if (typeof module === 'object' && module.exports) module.exports = api; else root.PotDemo = api;
})(typeof window !== 'undefined' ? window : globalThis);
