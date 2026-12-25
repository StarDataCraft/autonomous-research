// Thin wrapper around the WebAssembly build of engine/engine.c. SPEC and WASM64 are injected by web/build.py from the Python side.
declare const SPEC: { ints: string[]; floats: string[]; defaults: Record<string, number>; presets: Record<string, Record<string, number>>; stats: string[]; assay: string[]; actions: string[]; evalcfg: Record<string, number>; org: string[] };
declare const WASM64: string;
type Cfg = Record<string, number>;
const NG = 258, NASSAY = 24, NPROBE = 32, ORGW = 34;
const OF = { cell: 0, dir: 1, e: 2, m0: 3, m1: 4, sig: 5, hurt: 6, id: 7, parent: 8, founder: 9, birth: 10, mk0: 11, mk1: 12, code: 13, act: 14, target: 15, team: 16, gen: 17, inA: 18, inB: 19, inC: 20, inMeat: 21, given: 22, got: 23, nact: 24, noff: 31, dist: 32, tsum: 33 };
let wasmModule: Promise<WebAssembly.Module>;
class Engine {
  x: any; mem: ArrayBuffer; refound = 0; seed = 1;
  static async make(): Promise<Engine> {
    wasmModule ??= WebAssembly.compile(Uint8Array.from(atob(WASM64), c => c.charCodeAt(0)));
    const e = new Engine(); const i = await WebAssembly.instantiate(await wasmModule, {});
    e.x = i.exports; e.mem = e.x.memory.buffer; return e;
  }
  f32(p: number, n: number) { return new Float32Array(this.mem, p, n); }
  i32(p: number, n: number) { return new Int32Array(this.mem, p, n); }
  set(c: Cfg) { const p = this.x.cfg_ptr(), k = SPEC.ints.length, I = this.i32(p, k), F = this.f32(p + 4 * k, SPEC.floats.length);
    for (const key in c) { const a = SPEC.ints.indexOf(key), b = SPEC.floats.indexOf(key); if (a >= 0) I[a] = c[key]; else if (b >= 0) F[b] = c[key]; } }
  cfg(): Cfg { const p = this.x.cfg_ptr(), k = SPEC.ints.length, o: Cfg = {}; SPEC.ints.forEach((n, i) => o[n] = this.i32(p, k)[i]); SPEC.floats.forEach((n, i) => o[n] = +this.f32(p + 4 * k, 40)[i].toPrecision(6)); return o; }
  /** same founding rule as emlab/record.py: founders are random genomes, so retry worlds that die at once */
  found(c: Cfg, seed: number) { this.seed = seed; this.set({ ...SPEC.defaults, ...c });
    for (let k = 0; k < 50; k++) { this.x.init(seed + 100000 * k); this.x.step(1000); if (this.n >= 20) { this.x.init(seed + 100000 * k); this.refound = k; return; } } }
  step(n: number) { this.x.step(n); }
  get n(): number { return this.x.get(0); } get t(): number { return this.x.get(1); } get ns(): number { return this.x.get(2); }
  get L(): number { return this.i32(this.x.cfg_ptr(), 1)[0]; }
  oi() { return this.i32(this.x.org_ptr(), this.n * ORGW); } of() { return this.f32(this.x.org_ptr(), this.n * ORGW); }
  gp(k: number, shadow = false): number { return (shadow ? this.x.sgen_ptr() : this.x.gen_ptr()) + k * NG * 4; }
  genome(k: number) { return this.f32(this.gp(k), NG); }
  field(k: number) { return this.f32(this.x.field_ptr(k), this.L * this.L); }
  assay(gp: number) { const q = this.x.xfer_ptr(), a = q + NASSAY * 4; const code = this.x.do_assay(gp, q, a) >>> 0; return { code, q: this.f32(q, NASSAY).slice(), acts: this.i32(a, NPROBE).slice() }; }
  code(gp: number): number { const q = this.x.xfer_ptr(); return this.x.do_assay(gp, 0, 0) >>> 0; }
  stats(reset = true): Record<string, number> { const s = new Float64Array(this.mem, this.x.stat_ptr(), SPEC.stats.length), o: any = {}; SPEC.stats.forEach((k, i) => o[k] = s[i]); if (reset) this.x.reset_stats(); return o; }
  heap() { return this.x.__heap_base.value; }
  save(): Uint8Array { const n = this.x.save_size(), p = this.heap(); this.x.save(p); return new Uint8Array(this.mem, p, n).slice(); }
  load(b: Uint8Array) { const p = this.heap(); new Uint8Array(this.mem, p, b.length).set(b); this.x.load(p); }
  place(g: Float32Array, e = 1.5, team = 0): number { const p = this.x.xfer_ptr(); this.f32(p, NG).set(g); return this.x.place(p, e, team); }
  random(seed: number) { const p = this.x.xfer_ptr(); this.x.rand_genome(p, seed); return this.f32(p, NG).slice(); }
  mutate(g: Float32Array, seed: number) { const p = this.x.xfer_ptr(); this.f32(p, NG).set(g); this.x.mut_genome(p, seed, 1); return this.f32(p, NG).slice(); }
  evalSolo(g: Float32Array, seed: number, steps: number): [number, Float32Array] { const p = this.x.xfer_ptr(); this.f32(p, NG).set(g); const f = this.x.eval_solo(p, seed, steps, p + NG * 4); return [f, this.f32(p + NG * 4, 6).slice()]; }
}
function hill(codes: number[]): number { const m = new Map<number, number>(); codes.forEach(c => m.set(c, (m.get(c) || 0) + 1)); let h = 0; m.forEach(v => { const p = v / codes.length; h -= p * Math.log(p); }); return Math.exp(h); }
function mulberry(a: number) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
