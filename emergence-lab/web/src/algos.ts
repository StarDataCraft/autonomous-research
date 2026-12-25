// Port of emlab/algos.py: same genome, mutation and evaluation for all algorithms; only parent choice differs.
const STEPS = 400, POP = 100, GRID = 12, KNN = 15;
const cellOf = (b: number[]) => Math.floor(Math.min(Math.max(b[0], 0), .999) * GRID) * GRID + Math.floor(Math.min(Math.max(b[1], 0), .999) * GRID);
function runAlgo(e: Engine, alg: string, seed: number, budget: number, tick: (h: number[]) => void) {
  e.set({ ...SPEC.defaults, ...SPEC.evalcfg }); const r = mulberry(seed), sd = () => 1 + Math.floor(r() * 2147483646), pick = (n: number) => Math.floor(r() * n);
  let count = 0; const ev = (g: Float32Array) => { let f = 0; const b = [0, 0]; for (const w of [101, 202]) { const [fi, bi] = e.evalSolo(g, w, STEPS); f += fi / 2; b[0] += bi[0] / 2; b[1] += bi[1] / 2; } count++; return { g, f, b }; };
  type Ind = ReturnType<typeof ev>;
  let pop: Ind[] = Array.from({ length: POP }, () => ev(e.random(sd()))); const seen = new Map<number, Ind>(), all = new Map<number, Ind>(), arch: number[][] = []; let best = -9;
  const note = (i: Ind) => { const c = cellOf(i.b); if (i.f > 0 && (!seen.has(c) || i.f > seen.get(c).f)) seen.set(c, i); if (!all.has(c) || i.f > all.get(c).f) all.set(c, i); best = Math.max(best, i.f); };
  pop.forEach(note); const hist: number[][] = [[count, seen.size, best]];
  while (count < budget) {
    let par: Float32Array[];
    if (alg === 'random') par = pop.map(() => null);
    else if (alg === 'mapelites') { const v = [...all.values()]; par = pop.map(() => v[pick(v.length)].g); }
    else { let S = pop.map(i => i.f);
      if (alg === 'novelty') { const ref = pop.map(i => i.b).concat(arch); S = pop.map(i => { const d = ref.map(q => Math.hypot(q[0] - i.b[0], q[1] - i.b[1])).sort((a, b) => a - b); return d.slice(1, KNN + 1).reduce((a, b) => a + b, 0) / KNN; }); for (let j = 0; j < 3; j++) arch.push(pop[pick(POP)].b); }
      par = pop.map(() => { let b = pick(POP); for (let j = 0; j < 3; j++) { const q = pick(POP); if (S[q] > S[b]) b = q; } return pop[b].g; }); }
    pop = par.map(g => ev(g ? e.mutate(g, sd()) : e.random(sd()))); pop.forEach(note); hist.push([count, seen.size, best]); if (hist.length % 5 === 0) tick([count, seen.size, best]);
  }
  const v = [...(alg === 'mapelites' ? all.values() : pop)]; return { hist, final: Array.from({ length: 150 }, () => v[pick(v.length)].g) };
}
