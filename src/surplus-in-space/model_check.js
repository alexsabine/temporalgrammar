// B5. The mycelium model (src/mycelium/model.js, unchanged), where the truth is known.
// (a) length grown = length present + length withdrawn; (b) how much of the true withdrawal a ring method sees from five frames.
// Also: Surplus in space, s(v) = path - straight distance from the wood, with fusion on and off.
// Usage: node model_check.js > model_check_output.txt
const M = require('../mycelium/model.js'), DAYS = [8, 12, 16, 24, 30], RING = 0.5, A = [6, 10];
function rings(W) { const r = {}; for (const e of W.edges) { if (!e.alive) continue; const q = e.pts; for (let i = 2; i < q.length; i += 2) { const l = Math.hypot(q[i] - q[i - 2], q[i + 1] - q[i - 1]), d = Math.hypot((q[i] + q[i - 2]) / 2 - A[0], (q[i + 1] + q[i - 1]) / 2 - A[1]), k = Math.floor(d / RING); r[k] = (r[k] || 0) + l; } } return r; }
function surplus(W) { const hub = W.blocks[0].hub, N = W.nx.length, adj = Array.from({ length: N }, () => []); for (const e of W.edges) if (e.alive) { adj[e.a].push([e.b, e.len]); adj[e.b].push([e.a, e.len]); }
  const d = new Float64Array(N).fill(Infinity), done = new Uint8Array(N); d[hub] = 0; const heap = [[0, hub]];
  while (heap.length) { let bi = 0; for (let i = 1; i < heap.length; i++) if (heap[i][0] < heap[bi][0]) bi = i; const [dv, v] = heap.splice(bi, 1)[0]; if (done[v]) continue; done[v] = 1; for (const [o, l] of adj[v]) if (dv + l < d[o]) { d[o] = dv + l; heap.push([d[o], o]); } }
  let n = 0, s = 0, sx = 0, sy = 0, sxx = 0, sxy = 0; for (let i = 0; i < N; i++) { if (!isFinite(d[i]) || i === hub) continue; const D = Math.hypot(W.nx[i] - A[0], W.ny[i] - A[1]); if (D < 1.5) continue; const sv = d[i] - D; n++; s += sv; sx += D; sy += sv; sxx += D * D; sxy += D * sv; }
  return { n, mean: s / n, slope: (n * sxy - sx * sy) / (n * sxx - sx * sx) }; }
console.log('seed  grown  present  withdrawn  (present+withdrawn)/grown   true withdrawn d8-30   seen by rings   share seen   seen by whole-tray trace');
let okA = 0, okB = 0; const out = [];
for (const seed of [1, 2, 3, 4, 5]) { const W = M.create({ seed, inoculum: A, litter: 0, moisture: 0.7 }); let prev = null, seen = 0, w8 = 0, whole = 0, Lp = 0; const sp = [];
  for (const day of DAYS) { M.runTo(W, day); const r = rings(W), st = M.stats(W); if (prev) { for (const k of new Set([...Object.keys(r), ...Object.keys(prev)])) seen += Math.max(0, (prev[k] || 0) - (r[k] || 0)); whole += Math.max(0, Lp - st.len); } else w8 = st.withdrawn; prev = r; Lp = st.len; const u = surplus(W); sp.push(day + ': ' + u.mean.toFixed(2) + ' cm, ' + u.slope.toFixed(3) + '/cm'); }
  const st = M.stats(W), ratio = (st.len + st.withdrawn) / st.grown, tw = st.withdrawn - w8, share = seen / tw; if (Math.abs(ratio - 1) <= 0.02) okA++; if (share < 0.6) okB++;
  console.log(`${seed}     ${st.grown.toFixed(0)}    ${st.len.toFixed(0)}      ${st.withdrawn.toFixed(0)}        ${ratio.toFixed(3)}                       ${tw.toFixed(0)}                    ${seen.toFixed(0)}             ${share.toFixed(2)}         ${whole.toFixed(0)}`); out.push('  seed ' + seed + '  mean s(v), slope by day:  ' + sp.join('   ')); }
console.log((okA === 5 ? 'PASS' : 'FAIL') + ' B5a  grown = present + withdrawn within 2%: ' + okA + '/5');
console.log((okB === 5 ? 'PASS' : 'FAIL') + ' B5b  rings see under 60% of the true withdrawal: ' + okB + '/5');
console.log('\nSurplus in space, fusion on:'); out.forEach(l => console.log(l));
console.log('Surplus in space at day 12, fusion off / on (mean s(v) in cm; loops):');
for (const seed of [1, 2, 3, 4, 5]) { const a = M.runTo(M.create({ seed, inoculum: A, fusion: false }), 12), b = M.runTo(M.create({ seed, inoculum: A }), 12); console.log('  seed ' + seed + ': ' + surplus(a).mean.toFixed(2) + ' / ' + surplus(b).mean.toFixed(2) + '    loops ' + M.stats(a).loops + ' / ' + M.stats(b).loops); }
