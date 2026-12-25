// Runs the WebAssembly build and prints state hashes, for comparison with the native build.
import {readFileSync} from 'node:fs';
const NI=16; // leading integer fields of Config
const {instance}=await WebAssembly.instantiate(readFileSync(new URL('../build/engine.wasm',import.meta.url)),{});
const e=instance.exports;
for(const [cfg,seed,T] of JSON.parse(process.argv[2])){
  const p=e.cfg_ptr(),I=new Int32Array(e.memory.buffer,p,cfg.length),F=new Float32Array(e.memory.buffer,p,cfg.length);
  cfg.forEach((v,i)=>{if(i<NI)I[i]=v;else F[i]=v;}); e.init(seed); e.step(T); console.log(e.hash()>>>0);
}
