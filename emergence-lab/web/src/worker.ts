// Background experiments: every number shown in "What if" comes from here, i.e. from the engine.
const post = (m: any) => (self as any).postMessage(m);
self.onmessage = async (ev: MessageEvent) => {
  const m = ev.data; const e = await Engine.make();
  if (m.kind === 'algo') { const r = runAlgo(e, m.alg, m.seed, m.budget, h => post({ tick: h, alg: m.alg, seed: m.seed })); post({ done: 1, job: m, ...r }); return; }
  e.found(m.cfg, m.seed); const T = m.T, half = T / 2; const div: number[] = [], sdiv: number[] = [], pops: number[][] = [];
  while (e.t < T && e.n > 1) { e.step(Math.min(1000, T - e.t)); pops.push([e.t, e.n]);
    if (e.t === half) e.stats();
    if (e.t > half && e.t % 2000 === 0) for (const [arr, sh, n] of [[div, false, e.n], [sdiv, true, e.ns]] as [number[], boolean, number][]) { const c: number[] = []; for (let i = 0; i < 200; i++) c.push(e.code(e.gp(Math.floor(i * n / 200), sh))); arr.push(hill(c)); }
    post({ tick: e.t / T }); }
  const s = e.stats(), avg = (a: number[]) => a.length ? a.reduce((x, y) => x + y, 0) / a.length : NaN, food = s.inA + s.inB + s.inC + s.meat || 1; const o = e.of(), oi = e.oi(); let g = 0; for (let k = 0; k < e.n; k++) g += oi[k * ORGW + OF.gen];
  const acts = SPEC.actions.reduce((a, k) => a + s['a_' + k], 0) || 1;
  post({ done: 1, job: m, pops, out: { population: e.n > 1 ? s.popsum / s.steps : 0, diversity: avg(div), byproduct: s.inC / food, meat: s.meat / food, build: s.a_build / acts, share: s.shares / (s.faced || 1), generations: g / (e.n || 1), life: s.lifesum / (s.d_starve + s.d_age + s.d_kill || 1) } });
};
