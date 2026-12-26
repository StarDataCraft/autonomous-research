/* A free open model on the reader's own graphics chip. Only the model file is downloaded; the draft stays here. */
/* the library comes from the npm mirror, one fixed version; the browser refuses it if a single byte differs */
const LIB = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js', HASH = 'sha384-xFDNfwR3J/vPYzGjMr1VSM8LHIcA+ii2Ha4x+6WAuISKpT9I0dxgF/mVQW+I0kSd';
let AutoTokenizer, AutoModelForCausalLM, tok, model, stop;
async function lib() {
  if (stop) return; const u = URL.createObjectURL(new Blob([await (await fetch(LIB, { integrity: HASH, mode: 'cors' })).blob()], { type: 'text/javascript' })), T = await import(u);
  ({ AutoTokenizer, AutoModelForCausalLM } = T); T.env.allowLocalModels = false; T.env.backends.onnx.wasm.wasmPaths = new URL('./lib/tf/', self.location.href).href; stop = new T.InterruptableStoppingCriteria();
}
onmessage = async ({ data: d }) => {
  try {
    if (d.k === 'load') {
      const a = d.device ? null : await navigator.gpu?.requestAdapter(); if (!a && !d.device) return postMessage({ k: 'nogpu' }); await lib();
      const dtype = a?.features.has('shader-f16') ? 'q4f16' : 'q4', F = {};
      const progress_callback = p => { if (p.status === 'progress' && p.total) { F[p.file] = [p.loaded, p.total]; const s = Object.values(F).reduce((x, y) => [x[0] + y[0], x[1] + y[1]], [0, 0]); postMessage({ k: 'load', got: s[0], all: s[1] }); } };
      tok = await AutoTokenizer.from_pretrained(d.id, { progress_callback });
      model = await AutoModelForCausalLM.from_pretrained(d.id, { dtype: { embed_tokens: dtype, decoder_model_merged: dtype }, device: d.device || 'webgpu', progress_callback });
      return postMessage({ k: 'ready' });
    }
    if (d.k === 'ask') {
      stop.reset(); const inputs = tok.apply_chat_template([{ role: 'user', content: d.text }], { add_generation_prompt: true, return_dict: true, enable_thinking: false });
      const out = await model.generate({ ...inputs, max_new_tokens: d.max || 120, do_sample: false, stopping_criteria: stop }), n = inputs.input_ids.dims[1];
      return postMessage({ k: 'said', id: d.id, text: tok.batch_decode(out.slice(null, [n, null]), { skip_special_tokens: true })[0] });
    }
    if (d.k === 'stop') stop?.interrupt();
  } catch (e) { postMessage({ k: 'fail', id: d.id, m: String(e?.message || e) }); }
};
