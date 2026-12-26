/* PDF and pictures -> text with formulas in LaTeX. The page passes callbacks for progress; nothing leaves the browser. */
const MATH = /CMMI|CMSY|CMEX|CMBSY|CMMIB|MSAM|MSBM|EUFM|EUSM|EURM|RSFS|MTMI|MTSY|MTEX|MathJax|Math|STIX|Symbol|XITS|NewCMMath|txsy|pxsy|rtxmi|ntxmi|KaTeX_(?:Math|AMS|Size|Caligraphic)/i;
const CJK = /[\u3000-\u303f\uff01-\uff5e\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]/, FUN = /^(?:log|exp|sin|cos|tan|tanh|max|min|argmax|argmin|softmax|sigmoid|relu|elbo|kl|var|cov|det|dim|lim|sup|inf|with|and|for|where|if|s\.t|const)$/i;
let pool = [], seq = 0; const wait = new Map(), queue = [];
function workers(n) { while (pool.length < n) { const w = new Worker(new URL('./vision.js', import.meta.url), { type: 'module' }); w.free = true; const fin = (id, f) => { const j = wait.get(id); wait.delete(id); w.free = true; if (j) f(j); pump(); };
  w.onmessage = ({ data: d }) => fin(d.id, j => d.e ? j.no(Error(d.e)) : j.ok(d.r)); w.onerror = e => { for (const [id, j] of wait) if (j.w === w) fin(id, k => k.no(Error(e.message || 'reader failed'))); }; pool.push(w); } }
function pump() { for (const w of pool) if (w.free && queue.length) { const j = queue.shift(); w.free = false; j.w = w; wait.set(j.id, j); w.postMessage({ id: j.id, job: j.job, im: j.im, arg: j.arg }, [j.im]); } }
const job = (name, im, arg) => new Promise((ok, no) => { queue.push({ id: ++seq, job: name, im, arg, ok, no }); pump(); });
export function done() { pool.forEach(w => w.terminate()); pool = []; wait.clear(); queue.length = 0; }
const cores = () => Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));

const canvas = (w, h) => { const c = document.createElement('canvas'); c.width = Math.max(1, Math.round(w)); c.height = Math.max(1, Math.round(h)); return c; };
async function paint(page, width) { const v0 = page.getViewport({ scale: 1 }), scale = width / v0.width, v = page.getViewport({ scale }), c = canvas(v.width, v.height), g = c.getContext('2d', { willReadFrequently: true }); g.fillStyle = '#fff'; g.fillRect(0, 0, c.width, c.height); await page.render({ canvasContext: g, viewport: v }).promise; return { c, scale }; }

/* cut a region into formula rows: rows are separated by a clear blank band; a number such as (1.2) far to the right is dropped */
function rows(c, [x0, y0, x1, y1], em) {
  x0 = Math.max(0, Math.floor(x0)); y0 = Math.max(0, Math.floor(y0)); const w = Math.min(c.width, Math.ceil(x1)) - x0, h = Math.min(c.height, Math.ceil(y1)) - y0; if (w < 4 || h < 4) return [];
  const p = c.getContext('2d').getImageData(x0, y0, w, h).data, dark = (x, y) => { const i = (y * w + x) * 4; return p[i] + p[i + 1] + p[i + 2] < 480; }, bands = [];
  let a = -1, blank = 0; for (let y = 0; y <= h; y++) { let n = 0; if (y < h) for (let x = 0; x < w && !n; x++) if (dark(x, y)) n = 1; if (n) { if (a < 0) a = y; blank = 0; } else if (a >= 0 && (++blank > em * .5 || y === h)) { bands.push([a, y - blank + 1]); a = -1; blank = 0; } }
  const out = []; for (const [t, b] of bands) { const runs = []; let s = -1, gap = 0; for (let x = 0; x <= w; x++) { let n = 0; if (x < w) for (let y = t; y < b && !n; y++) if (dark(x, y)) n = 1; if (n) { if (s < 0) s = x; gap = 0; } else if (s >= 0 && (++gap > em * 3 || x === w)) { runs.push([s, x - gap + 1]); s = -1; gap = 0; } }
    if (runs.length > 1) { const l = runs.at(-1); if (l[1] - l[0] < em * 3.5 && b - t > 0) runs.pop(); } if (!runs.length) continue; const l = runs[0][0], r = runs.at(-1)[1]; if (b - t < em * .3 || r - l < em) continue; const m = em * .25; out.push([x0 + l - m, y0 + t - m, r - l + 2 * m, b - t + 2 * m]); }
  return out;
}
function crop(c, [x, y, w, h]) { const o = canvas(w, h), g = o.getContext('2d'); g.fillStyle = '#fff'; g.fillRect(0, 0, o.width, o.height); g.drawImage(c, x, y, w, h, 0, 0, o.width, o.height); return o; }
/* the recogniser spells words out with spaces and uses old font switches */
const GREEK = Object.fromEntries('α alpha β beta γ gamma δ delta ε epsilon ϵ epsilon ζ zeta η eta θ theta ι iota κ kappa λ lambda μ mu ν nu ξ xi π pi ρ rho σ sigma τ tau φ phi ϕ phi χ chi ψ psi ω omega Γ Gamma Δ Delta Θ Theta Λ Lambda Ξ Xi Π Pi Σ Sigma Φ Phi Ψ Psi Ω Omega'.split(' ').reduce((a, x, i, l) => i % 2 ? a : [...a, [x, l[i + 1]]], []));
function tidy(t) {
  t = t.replace(/\\(operatorname\s*\*?|mathrm|mathbf|mathit|mathsf|text|bf|rm)\s*\{([^{}]*)\}/g, (_, c, x) => { x = x.replace(/\s+/g, ''); c = c.replace(/\s/g, ''); return /^(operatorname|mathrm)$/.test(c) && /^(exp|log|sin|cos|tanh|max|min|lim|ln|det)$/.test(x) ? `\\${x} ` : `\\${c}{${x}}`; });
  t = t.replace(/\{\s*\\(bf|rm)\s+(\\?[A-Za-z]+)\s*\}/g, (_, c, x) => `{\\math${c}{${x}}}`).replace(/\\(textstyle|displaystyle|scriptstyle|bigl|bigr|big|Big|Bigl|Bigr|biggl|biggr)\b\s*/g, '').replace(/_\s*\{\s*\\circ\s*\}\s*$/, '');
  t = t.replace(/(?<![A-Za-z\\])(?:[a-z] ){2,}[a-z](?![A-Za-z])/g, x => { const y = x.replace(/ /g, ''); return FUN.test(y) ? `\\mathrm{${y}}` : x; }).replace(/[\s,.;]+$/, '');
  return /\\begin|&|\\\\/.test(t) ? t.replace(/\s+/g, ' ').trim() : plain(t);
}
/* rewrite the recogniser's brace-heavy output the way a person would type it */
const AR = { frac: 2, dfrac: 2, tfrac: 2, binom: 2, sqrt: 1, hat: 1, widehat: 1, bar: 1, tilde: 1, widetilde: 1, vec: 1, dot: 1, ddot: 1, overline: 1, underline: 1, mathcal: 1, mathbf: 1, mathrm: 1, mathbb: 1, mathit: 1, mathsf: 1, operatorname: 1, 'operatorname*': 1, text: 1, boldsymbol: 1, overbrace: 1, underbrace: 1, stackrel: 2 };
export function plain(t) {
  const k = t.match(/\\(?:operatorname\s*\*|[A-Za-z]+|.)|[{}_^]|[^\s{}\\_^]/g) || []; let i = 0;
  const group = () => { const a = []; while (i < k.length && k[i] !== '}') { const n = atom(); if (n) a.push(n); } i++; return a; };
  const arg = () => { if (i >= k.length) return []; if (k[i] === '{') { i++; return group(); } return [atom()]; };
  const flat = a => a.length === 1 && a[0].g ? flat(a[0].g) : a, join = a => a.reduce((s, n) => { const x = str(n); return s + (/\\[A-Za-z]+$/.test(s) && /^[A-Za-z]/.test(x) ? ' ' : '') + x; }, '');
  const str = n => typeof n === 'string' ? n : n.g ? (flat(n.g).length < 2 ? join(flat(n.g)) : `{${join(n.g)}}`) : n.sc ? `${n.sc}{${join(flat(n.a))}}` : n.c + n.a.map(a => `{${join(flat(a))}}`).join('');
  function atom() { const x = k[i++]; if (x === '{') { const g = group(); return !g.length ? null : k[i] === '_' || k[i] === '^' ? { g } : g.length < 2 ? g[0] : { sp: g }; } if (x === '}') return null; if (x === '_' || x === '^') return { sc: x, a: arg() };
    if (x[0] === '\\') { const c = x.slice(1).replace(/\s/g, ''); if (/^(mathrel|mathop|mathbin|mathord|left|right)$/.test(c)) return c[0] === 'm' ? { sp: arg() } : '\\' + c; if (AR[c]) { const o = c === 'sqrt' && k[i] === '[' ? (() => { let s = ''; while (i < k.length && (s += k[i++]).slice(-1) !== ']'); return s; })() : ''; return { c: '\\' + c + o, a: [...Array(AR[c])].map(arg) }; } return '\\' + c; } return x; }
  const open = a => a.flatMap(n => n.sp ? open(n.sp) : n.g ? [{ g: open(n.g) }] : n.sc ? [{ sc: n.sc, a: open(n.a) }] : n.a ? [{ c: n.c, a: n.a.map(open) }] : [n]);
  const a = []; while (i < k.length) { const n = atom(); if (n) a.push(n); } return join(open(a));
}
/* letters and digits, order ignored: the PDF's own text must agree with what was read from the picture */
const sig = s => [...s.normalize('NFKD').replace(/[\u0300-\u036f]/g, '')].map(c => GREEK[c] ? `<${GREEK[c].replace('epsilon', 'e')}>` : /[A-Za-z0-9]/.test(c) ? c : '').filter(Boolean).sort().join('');
const sigT = t => sig(t.replace(/\\begin\s*\{[^}]*\}(\s*\{[^{}]*\})?|\\end\s*\{[^}]*\}/g, '').replace(/\\(?:var)?([A-Za-z]+)/g, (_, c) => { const g = Object.keys(GREEK).find(k => GREEK[k] === c); return g || (/^(exp|log|sin|cos|tanh|max|min|lim|ln|det|arg)$/.test(c) ? c : c === 'ell' ? 'l' : ''); }));
const agree = (tex, txt) => { const a = [...sigT(tex)], b = [...sig(txt)]; let i = 0, j = 0, d = 0; while (i < a.length || j < b.length) a[i] === b[j] ? (i++, j++) : (d++, j >= b.length || i < a.length && a[i] < b[j] ? i++ : j++); return d === 0; };
const count = (t, c) => t.split(c).length;
const small = c => c.toDataURL('image/png');
async function readFormula(c, box, page, shots) { const o = crop(c, box), shot = small(o), r = await job('formula', await createImageBitmap(o)); let t = tidy(r.tex).replace(/\\tag\s*\{[^}]*\}/g, '').replace(/\$/g, ' ').trim(), ok = r.conf >= .8; if (t) try { window.katex?.renderToString(t, { throwOnError: true, strict: false }); } catch { ok = false; } if (!t) return ''; if (/[=+\-<>(]$/.test(t) || count(t, '(') !== count(t, ')')) ok = false; const q = { tex: t, img: shot, conf: r.conf, ok, page, k: shots.length }; shots.push(q); return q; }

const isFormula = its => { let m = 0, o = 0; for (const a of its) { if (CJK.test(a.str)) return false; for (const w of a.str.trim().split(/\s+/)) if (w) a.math ? m += w.length : /^[A-Za-z]{3,}[,.]?$/.test(w) && !FUN.test(w.replace(/[,.]$/, '')) ? o += w.length * 2 : 0; } return m >= 4 && o < m * .5; };

async function textPage(page, n, shots, tick, want) {
  const tc = await page.getTextContent(); await page.getOperatorList(); const fam = {}; const name = f => fam[f] ??= (() => { try { return page.commonObjs.get(f)?.name || ''; } catch { return ''; } })();
  const H = page.getViewport({ scale: 1 }).height, L = []; let y = null, h = 0, cur = [];
  const end = gap => { if (cur.length) L.push({ its: cur, gap }); cur = []; };
  for (const a of tc.items) { const ny = a.transform[5]; if (y !== null && Math.abs(ny - y) > Math.max(4, h * .6)) end(Math.abs(ny - y) > h * 2.1); cur.push({ str: a.str, x: a.transform[4], y: ny, w: a.width, h: a.height || Math.abs(a.transform[3]) || 10, math: MATH.test(name(a.fontName)), fam: name(a.fontName) }); if (a.str.trim()) { y = ny; h = a.height || h; } } end(true);
  for (const l of L) { const s = l.its.filter(a => a.str.trim()); l.txt = l.its.map(a => a.str).join(''); l.ink = s; if (!s.length) continue; l.em = Math.max(...s.map(a => a.h)); l.b = [Math.min(...s.map(a => a.x)), Math.min(...s.map(a => H - a.y - a.h * .95)), Math.max(...s.map(a => a.x + a.w)), Math.max(...s.map(a => H - a.y + a.h * .3))]; }
  const lines = L.filter(l => l.ink.length), out = []; for (const l of lines) l.f = want && isFormula(l.ink);
  /* pieces of one display: neighbours on the page, all without prose */
  const near = (p, q) => q.b[1] - p.b[3] < Math.max(p.em, q.em) * 1.1 && p.b[1] - q.b[3] < Math.max(p.em, q.em) * 1.1, G = [];
  for (const l of lines) { const g = G.at(-1); const frag = !CJK.test(l.txt) && l.txt.trim().length < 14 && !/[A-Za-z]{4,}/.test(l.txt); if (g?.f && (l.f || frag) && near(g, l)) { g.ls.push(l); g.b = [Math.min(g.b[0], l.b[0]), Math.min(g.b[1], l.b[1]), Math.max(g.b[2], l.b[2]), Math.max(g.b[3], l.b[3])]; g.em = Math.max(g.em, l.em); } else G.push({ f: l.f, ls: [l], b: [...l.b], em: l.em }); }
  let pic = null; const get = async () => pic ??= await paint(page, page.getViewport({ scale: 1 }).width * 2.6);
  for (const g of G) {
    if (g.f) { const txt = g.ls.map(l => l.txt).join(' '); if (/[=<>≤≥∈∼~→∝≈]/.test(txt) || g.ls.length > 1 || txt.replace(/\s/g, '').length > 7) { const { c, scale: k } = await get(), rs = rows(c, [g.b[0] * k - 6, (g.b[1] - g.em * .7) * k, g.b[2] * k + 6, (g.b[3] + g.em * .7) * k].map((v, i) => v), g.em * k);
        /* the margin may catch the neighbouring text line: keep rows whose middle is inside the display */
        const ys = g.ls.flatMap(l => [l.b[1] * k, l.b[3] * k]), lo = Math.min(...ys), hi = Math.max(...ys), t = rs.filter(r => r[1] + r[3] / 2 > lo && r[1] + r[3] / 2 < hi).map(b => readFormula(c, b, n, shots).then(x => (tick(), x))); const own = g.ls.flatMap(l => l.its.filter(a => !/CMEX|Ext/i.test(a.fam)).map(a => a.str)).join('').replace(/\(\d+(?:\.\d+)*[a-z]?\)\s*$/, ''); out.push({ eq: t, own }); continue; } }
    for (const l of g.ls) { /* formulas inside a sentence: only those that state something */
      const parts = []; let run = []; const flush = async () => { if (!run.length) return; const s = run.map(a => a.str).join(''), ink = run.filter(a => a.str.trim()); if (want && l.its.some(a => CJK.test(a.str) || /[A-Za-z]{4,}/.test(a.str) && !a.math) && /[=∏∑√∼]/.test(s) && s.replace(/\s/g, '').length > 6 && ink.length > 2 && !/[,，(（]\s*$/.test(s)) { const { c, scale: k } = await get(), x0 = Math.min(...ink.map(a => a.x)), x1 = Math.max(...ink.map(a => a.x + a.w)), b = [x0 * k - 3, l.b[1] * k, (x1 - x0) * k + 6, (l.b[3] - l.b[1]) * k]; parts.push(readFormula(c, b, n, shots).then(q => { tick(); if (q) q.ok &&= agree(q.tex, ink.filter(a => !/CMEX|Ext/i.test(a.fam)).map(a => a.str).join('')); return q?.ok && !/\\begin/.test(q.tex) ? `$${q.tex}$` + (s.match(/[，。,.；;]\s*$/) || [''])[0] : s; })); } else parts.push(s); run = []; };
      for (const a of l.its) { const m = a.math || run.length && !CJK.test(a.str) && !/[A-Za-z]{4,}|[，。；：]/.test(a.str); if (m) run.push(a); else { await flush(); parts.push(a.str); } } await flush(); out.push({ parts, gap: l.gap }); }
  }
  return async () => { let s = ''; for (const o of out) s += o.eq ? show((await Promise.all(o.eq)).filter(Boolean), o.own) : (await Promise.all(o.parts)).join('') + (o.gap ? '\n\n' : '\n'); return s; };
}

/* a formula that could not be confirmed stays a picture and takes no part in the checks */
function show(qs, own) { if (own != null && !agree(qs.map(q => q.tex).join(' '), own)) { if (qs.length < 2) qs.forEach(q => q.ok = false); else { const all = sig(own); qs.forEach(q => { let rest = all; q.ok &&= [...sigT(q.tex)].every(c => rest.includes(c) && (rest = rest.replace(c, ''), true)); }); } }
  return qs.map(q => { if (!q.ok) return `\n\n⟦pic:${q.k}⟧\n\n`; if (q.tex.length < 9 && !/[=<>~]|\\(?:in|sim|le|ge|to)/.test(q.tex)) return `$${q.tex}$`; const m = q.tex.match(/^\\begin\s*\{array\}\s*\{\s*[lrc ]+\}(.*)\\end\s*\{array\}$/); return (m && !m[1].includes('begin') ? m[1].split(/\\\\/).map(x => x.replace(/&/g, '').trim().replace(/^\{\s*\{(.*)\}\s*\}$/, '$1').trim()).filter(Boolean) : [q.tex]).flatMap(x => /\\begin/.test(x) ? [x] : plain(x).split(/\\q?quad|\\(?:mathrm|text)\{(?:where|and|with|for|if|s\.t\.)\}/).map(y => y.replace(/^[\s,;]+|[\s,;.]+$/g, '')).filter(Boolean)).map(x => `\n\n$$${x}$$\n\n`).join(''); }).join(''); }
/* a page without text: find lines and formulas in the picture */
async function picturePage(c, n, shots) {
  const [bs, ly] = await Promise.all([job('findText', await createImageBitmap(c)), job('layout', await createImageBitmap(c))]), A = b => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]), inside = (a, b) => A([Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.min(a[2], b[2]), Math.min(a[3], b[3])]) / (A(a) || 1);
  let eq = ly.filter(l => l.c === 9).map(l => l.b), fig = ly.filter(l => l.c === 2).map(l => l.b), tx = bs.filter(b => !fig.some(f => inside(b, f) > .6)); const em = median(tx.map(b => b[3] - b[1])) || 24;
  /* a formula box grows over the pieces of text it cuts through, unless that is a full line of prose */
  eq = eq.map(e => { const p = tx.filter(b => inside(b, e) > .5); return [Math.min(e[0], ...p.map(b => b[0])), Math.min(e[1], ...p.map(b => b[1])) - em * .15, Math.max(e[2], ...p.map(b => b[2])), Math.max(e[3], ...p.map(b => b[3])) + em * .15]; });
  const all = tx.filter(b => !eq.some(e => inside(b, e) > .5)), read = await split('lines', c, all);
  let its = all.map((b, i) => ({ b, s: read[i].conf > .5 ? wide(read[i].s) : '' })).filter(a => a.s);
  for (const e of eq) { const t = await Promise.all(rows(c, e, em * .8).map(b => readFormula(c, b, n, shots))); its.push({ b: e, s: show(t.filter(Boolean).map(q => (q.ok &&= q.conf > .9, q))).trim(), eq: true }); }
  const mid = c.width / 2, L = its.filter(a => a.b[2] < mid * 1.04), R = its.filter(a => a.b[0] > mid * .96), two = L.length > 5 && R.length > 5 && L.length + R.length > its.length * .8, ord = a => two && a.b[0] > mid * .96 ? 1 : 0;
  its.sort((a, b) => ord(a) - ord(b) || (Math.abs((a.b[1] + a.b[3] - b.b[1] - b.b[3]) / 2) < em * .5 ? a.b[0] - b.b[0] : a.b[1] - b.b[1]));
  const left = [0, 1].map(k => Math.min(...its.filter(a => ord(a) === k && !a.eq).map(a => a.b[0]))); let s = '', p = null;
  for (const a of its) { const same = p && ord(p) === ord(a) && Math.abs(a.b[1] + a.b[3] - p.b[1] - p.b[3]) / 2 < em * .5; s += !p ? '' : same ? ' ' : a.eq || p.eq || a.b[1] - p.b[3] > em * .95 || a.b[0] - left[ord(a)] > em * 1.2 ? '\n\n' : '\n'; s += a.s; p = a; }
  return s + '\n\n';
}
/* the reader prints Western marks after Chinese text; that is not the author's punctuation */
const wide = s => s.replace(/([\u4e00-\u9fff\u3040-\u30ff）」』”])([,;:?!])(?!\d)\s*/g, (_, c, p) => c + { ',': '，', ';': '；', ':': '：', '?': '？', '!': '！' }[p]);
const median = a => [...a].sort((x, y) => x - y)[a.length >> 1];
async function split(name, c, bs) { const k = Math.min(pool.length, Math.ceil(bs.length / 6)) || 1, r = await Promise.all([...Array(k)].map(async (_, i) => job(name, await createImageBitmap(c), bs.filter((_, j) => j % k === i)))); return bs.map((_, j) => r[j % k][j / k | 0]); }

export async function readPdf(buf, { step, from = 1, to = 1e9, skip = () => false }) {
  const P = await import('./lib/pdf/pdf.min.mjs'); P.GlobalWorkerOptions.workerSrc = new URL('./lib/pdf/pdf.worker.min.mjs', import.meta.url).href;
  const d = await P.getDocument({ data: buf, cMapUrl: 'lib/pdf/cmaps/', cMapPacked: true, isEvalSupported: false }).promise, shots = [], N = Math.min(to, d.numPages); let s = '', scans = 0, nf = 0; workers(cores());
  try { for (let i = from; i <= N; i++) { step(i, N, nf); const page = await d.getPage(i), tc = await page.getTextContent();
      if (tc.items.reduce((a, b) => a + b.str.trim().length, 0) < 20) { const { c } = await paint(page, 1600); if (!blank(c)) { scans++; s += await picturePage(c, i, shots) + '\f'; } }
      else s += await (await textPage(page, i, shots, () => step(i, N, ++nf), !skip()))() + '\f';
      page.cleanup(); } } finally { done(); }
  return { text: s, shots, scans, pages: N };
}
const blank = c => { const p = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 0; i < p.length; i += 40) if (p[i] < 140) n++; return n < 30; };
export async function readPicture(blob, { step }) { const im = await createImageBitmap(blob), w = Math.min(2400, Math.max(1200, im.width)), c = canvas(w, im.height * w / im.width); c.getContext('2d', { willReadFrequently: true }).drawImage(im, 0, 0, c.width, c.height); workers(cores()); step(1, 1, 0); const shots = []; try { return { text: await picturePage(c, 1, shots), shots, scans: 1, pages: 1 }; } finally { done(); } }
