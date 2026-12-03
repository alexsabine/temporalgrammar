/* quick look at what the model does; not a test */
const JM = require('./model.js');
const W = +(process.argv[2] || 1), secs = +(process.argv[3] || 60), hour = process.argv[4] === undefined ? 20.2 : +process.argv[4], depth = +(process.argv[5] || 16);
const J = JM.make({ seed: 3, hour, depth }), S = J.S;
console.log('rest: r/L', JM.R_REST.toFixed(3), 'rM(q=1)/rM(0)', (JM.tab(JM.TAB.rM, 1) / JM.tab(JM.TAB.rM, 0)).toFixed(3), 'V1/V0', (JM.tab(JM.TAB.V, 1) / JM.tab(JM.TAB.V, 0)).toFixed(3), 'h/r rest', (-JM.tab(JM.TAB.yM, 0) / JM.tab(JM.TAB.rMax, 0)).toFixed(2), 'h/r q1', (-JM.tab(JM.TAB.yM, 1) / JM.tab(JM.TAB.rMax, 1)).toFixed(2));
let qmax = 0, qmin = 9, tmax = 0, up = 0, n = 0, vs = 0, t0 = Date.now(), caught0 = 0;
const steps = Math.round(secs * 60);
for (let i = 0; i < steps; i++) {
  J.step(1 / 60, W); if (i > steps / 3) { qmax = Math.max(qmax, S.qm); qmin = Math.min(qmin, S.qm); tmax = Math.max(tmax, S.thrust); if (S.qmd > 0.05) up++; n++; vs += S.speed; }
  if (i % Math.round(steps / 8) === 0) console.log(`t=${S.tm.toFixed(1)} h=${S.hour.toFixed(2)} z=${(-S.p[1]).toFixed(1)} T=${S.T.toFixed(1)} lux=${S.lux.toExponential(1)} f=${(1 / S.period).toFixed(2)} v=${(S.speed * 100).toFixed(2)}cm/s ay=${S.a[1].toFixed(2)} dv=${S.dv.toFixed(2)} G=${S.G.toFixed(2)} Rv=${S.Rv.toFixed(1)} Cs=${S.Cs.toFixed(1)} D=${(S.D * 100).toFixed(2)} prey=${S.preyDens.toFixed(0)} act=${J.prey.active} caught=${S.caught} eaten=${S.eaten} resp=${S.resp.toFixed(2)} hung=${S.hunger.toFixed(2)} rings=${S.rings.length} health=${S.health.toFixed(2)}`);
}
console.log('q range', qmin.toFixed(2), qmax.toFixed(2), 'duty', (up / n).toFixed(2), 'peak thrust mN', (tmax * 1000).toFixed(2), 'mean speed cm/s', (vs / n * 100).toFixed(2), 'Re', S.Re.toFixed(0), 'cyc', JSON.stringify(S.cyc), 'ms/frame', ((Date.now() - t0) / steps).toFixed(3));
