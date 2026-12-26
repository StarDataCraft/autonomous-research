/* Reads pictures of text and formulas inside the browser. All models sit next to this page. */
import * as ort from './lib/ort/ort.wasm.min.mjs';
ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = new URL('./lib/ort/', import.meta.url).href;
const S = {}, J = {};
const net = n => S[n] ??= ort.InferenceSession.create(new URL(`./models/${n}.onnx`, import.meta.url).href, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
const json = n => J[n] ??= fetch(new URL(`./models/${n}.json`, import.meta.url)).then(r => r.json());
const T = (d, s, t = 'float32') => new ort.Tensor(t, d, s);
async function one(n, feeds) { const s = await net(n); const o = await s.run(feeds ? Object.fromEntries(s.inputNames.map((k, i) => [k, feeds[i]])) : {}); return s.outputNames.map(k => o[k]); }

/* a part of the picture, resized; white where the box leaves the page */
function cut(im, x, y, w, h, W, H, mean, std, bgr) {
  const c = new OffscreenCanvas(W, H), g = c.getContext('2d', { willReadFrequently: true }); g.fillStyle = '#fff'; g.fillRect(0, 0, W, H); g.imageSmoothingQuality = 'high';
  g.drawImage(im, x, y, w, h, 0, 0, W, H); const p = g.getImageData(0, 0, W, H).data, n = W * H, a = new Float32Array(3 * n);
  for (let k = 0; k < 3; k++) { const s = bgr ? 2 - k : k; for (let i = 0; i < n; i++) a[k * n + i] = (p[i * 4 + s] / 255 - mean[k]) / std[k]; } return a;
}
const half = [.5, .5, .5];

async function formula(im) {
  const v = await json('formula-vocab'), [h] = await one('formula-encoder', [T(cut(im, 0, 0, im.width, im.height, 384, 384, half, half), [1, 3, 384, 384])]);
  const ids = [2n]; let lp = 0, low = 1;
  for (let k = 0; k < 220; k++) {
    const [o] = await one('formula-decoder', [T(BigInt64Array.from(ids), [1, ids.length], 'int64'), h]), V = o.dims[2], l = o.data.subarray((ids.length - 1) * V, ids.length * V);
    let b = 0, z = 0; for (let i = 1; i < V; i++) if (l[i] > l[b]) b = i; for (let i = 0; i < V; i++) z += Math.exp(l[i] - l[b]);
    lp -= Math.log(z); low = Math.min(low, 1 / z); if (b === 2) return { tex: ids.slice(1).map(i => v[Number(i)] || '').join('').trim(), conf: Math.exp(lp / ids.length), low };
    ids.push(BigInt(b));
  }
  return { tex: '', conf: 0, low: 0 };                                  /* never finished: not a reading */
}

async function findText(im) {
  const r = 960 / im.width, W = 960, H = Math.round(im.height * r / 32) * 32, [o] = await one('text-find', [T(cut(im, 0, 0, im.width, im.height, W, H, half, half, true), [1, 3, H, W])]);
  const p = o.data, seen = new Uint8Array(W * H), out = [], st = [];
  for (let s = 0; s < W * H; s++) {
    if (seen[s] || p[s] < .3) continue; let x0 = W, x1 = 0, y0 = H, y1 = 0, n = 0, sum = 0; st.push(s); seen[s] = 1;
    while (st.length) { const q = st.pop(), x = q % W, y = q / W | 0; n++; sum += p[q]; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
      for (const t of [x ? q - 1 : -1, x < W - 1 ? q + 1 : -1, q - W, q + W]) if (t >= 0 && t < W * H && !seen[t] && p[t] >= .3) { seen[t] = 1; st.push(t); } }
    const w = x1 - x0 + 1, h = y1 - y0 + 1; if (n < 12 || sum / n < .5) continue;
    const d = w * h * 1.6 / (2 * (w + h)); out.push([Math.max(0, (x0 - d) / r), Math.max(0, (y0 - d) / (H / im.height)), Math.min(im.width, (x1 + d) / r), Math.min(im.height, (y1 + d) / (H / im.height))]);
  }
  return out;
}

async function readLine(im, [x0, y0, x1, y1]) {
  const c = await json('text-chars'), w = x1 - x0, h = y1 - y0, W = Math.max(48, Math.min(3200, Math.ceil(48 * w / h / 8) * 8)), [o] = await one('text-read', [T(cut(im, x0, y0, w, h, W, 48, half, half, true), [1, 3, 48, W])]);
  const [, N, V] = o.dims; let s = '', last = 0, sc = 0, n = 0;
  for (let t = 0; t < N; t++) { const l = o.data.subarray(t * V, t * V + V); let b = 0; for (let i = 1; i < V; i++) if (l[i] > l[b]) b = i; if (b && b !== last) { s += c[b]; sc += l[b]; n++; } last = b; }
  return { s, conf: n ? sc / n : 0 };
}

/* PicoDet layout model; only class 9 (equation) and 2 (figure), 4 (table) are used */
async function layout(im) {
  const W = 608, H = 800, o = await one('layout', [T(cut(im, 0, 0, im.width, im.height, W, H, [.485, .456, .406], [.229, .224, .225]), [1, 3, H, W])]), out = [];
  [8, 16, 32, 64].forEach((st, k) => { const sc = o[k].data, bx = o[k + 4].data, fw = Math.ceil(W / st);
    for (let i = 0; i < sc.length / 10; i++) { let b = 0; for (let c = 1; c < 10; c++) if (sc[i * 10 + c] > sc[i * 10 + b]) b = c; const s = sc[i * 10 + b]; if (s < .4) continue;
      const cx = (i % fw + .5) * st, cy = ((i / fw | 0) + .5) * st, d = [0, 1, 2, 3].map(e => { let z = 0, v = 0; const q = bx.subarray(i * 32 + e * 8, i * 32 + e * 8 + 8), m = Math.max(...q); q.forEach((x, j) => { const p = Math.exp(x - m); z += p; v += p * j; }); return v / z * st; });
      out.push({ c: b, s, b: [(cx - d[0]) * im.width / W, (cy - d[1]) * im.height / H, (cx + d[2]) * im.width / W, (cy + d[3]) * im.height / H] }); } });
  out.sort((a, b) => b.s - a.s); const keep = []; for (const a of out) if (!keep.some(k => k.c === a.c && over(a.b, k.b) > .4)) keep.push(a); return keep;
}
const area = b => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]), over = (a, b) => area([Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.min(a[2], b[2]), Math.min(a[3], b[3])]) / Math.min(area(a), area(b));

const jobs = { formula, findText, layout, lines: async (im, bs) => { const r = []; for (const b of bs) r.push(await readLine(im, b)); return r; } };
onmessage = async ({ data: d }) => { try { const r = await jobs[d.job](d.im, d.arg); d.im?.close?.(); postMessage({ id: d.id, r }); } catch (e) { postMessage({ id: d.id, e: String(e?.message || e) }); } };
