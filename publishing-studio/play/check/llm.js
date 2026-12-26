/* A free open model on the reader's own graphics chip. Only the model file is downloaded; the draft stays here. */
import { AutoTokenizer, AutoModelForCausalLM, env, InterruptableStoppingCriteria } from './lib/tf/transformers.min.js';
env.allowLocalModels = false; env.backends.onnx.wasm.wasmPaths = new URL('./lib/tf/', import.meta.url).href;
let tok, model; const stop = new InterruptableStoppingCriteria();
onmessage = async ({ data: d }) => {
  try {
    if (d.k === 'load') {
      const a = d.device ? null : await navigator.gpu?.requestAdapter(); if (!a && !d.device) return postMessage({ k: 'nogpu' });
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
    if (d.k === 'stop') stop.interrupt();
  } catch (e) { postMessage({ k: 'fail', id: d.id, m: String(e?.message || e) }); }
};
