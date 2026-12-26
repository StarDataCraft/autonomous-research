/* Runs the Python checker off the main thread. Every file it loads sits next to this page. */
importScripts('engine/pyodide.js');
let py, math = false;
const say = (k, v) => postMessage({ k, ...v });
async function boot() {
  say('step', { s: 'engine' });
  py = await loadPyodide({ indexURL: new URL('engine/', self.location.href).href });
  py.unpackArchive(await (await fetch('engine/sps.zip')).arrayBuffer(), 'zip', { extractDir: '/home/pyodide' });
  py.globals.set('TERMS', await (await fetch('engine/terms.json')).text());
  py.runPython('import json, sys\nfrom sps import web as B\nTERMS = json.loads(TERMS)\nDOC = None');
}
const ready = boot().catch(e => say('fail', { m: String(e) }));
onmessage = async ({ data: d }) => {
  await ready; if (!py) return;
  try {
    if (d.k === 'check') {
      say('step', { s: 'read' });
      py.globals.set('NAME', d.name); py.globals.set('RAW', new Uint8Array(d.raw)); py.globals.set('OWN', JSON.stringify(d.own || []));
      py.globals.set('tick', (i, n, t) => say('step', { s: 'check', i, n, t }));
      py.runPython('RAW = bytes(RAW.to_py())\nSRC, CHS = B.load(NAME, RAW)');
      const need = py.runPython(`any(p in e.text for c in CHS for e in c.elements for p in ("mathcal", "\\\\log p", "\\\\epsilon", "交叉熵", "cross-entropy"))`);
      if (need && !math) {
        say('step', { s: 'math' });
        for (const f of ['mpmath', 'sympy']) py.unpackArchive(await (await fetch(`engine/${f}.zip`)).arrayBuffer(), 'zip', { extractDir: '/home/pyodide' });
        math = true;
      }
      const r = py.runPython('RES = B.check(CHS, TERMS, json.loads(OWN), word=NAME.lower().endswith(".docx"), pdf=NAME.endswith(".pdftext"), progress=tick)\njson.dumps({"src": SRC, "doc": B.document(CHS), **RES}, ensure_ascii=False, default=str)');
      say('done', { r });
    }
    if (d.k === 'docx') {
      py.globals.set('NOTES', JSON.stringify(d.notes));
      const b = py.runPython('B.annotate_docx(RAW, json.loads(NOTES))').toJs();
      postMessage({ k: 'file', b }, [b.buffer]);
    }
  } catch (e) { say('fail', { m: String(e).split('\n').filter(x => x.trim()).slice(-1)[0] }); }
};
